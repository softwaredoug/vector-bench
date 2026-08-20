This is a python repo managed by uv

# Mandatory reading:

Examine the README.md before proceeding.

# Development Practices

## Depedencies

This project depends on the cheat-at-search library located here for datasets and utilities:
https://github.com/softwaredoug/cheat-at-search

Install this directly from git.

It also depends on `h5py` for portable HDF5 index and query files.

## Vector Bench: How to develop code

When you're asked to make a functional change to vector-bench's code, follow a TDD flow:

1. ALWAYS create an e2e test
2. Run the test, ensure it fails
3. Make the functional change
4. Run the test, ensure it passes

## What is a good e2e test?

e2e tests 'look like' calling the application from the command line. Specifically, for this application call a
`main` function with the correct command line arguments.

Depending on the script main might mean the prepare script's main, the benchmark script's main, etc

e2e tests should test as much functionality as possible. As cheat-at-search is a very close dependency, its
also ok to include this in the testing boundary. 

The best dataset to use for testing is dougs_blog_data, which has a small number of blog posts and queries.

We generally want to avoid mocking, except when a network call is made or filesystem interaction occurs.

### e2e tests not needed for everything in exps/

Note for the individual experiments (more on tehse below), the expected test flow does not include a vector-bench
originated e2e

You can just create unit tests that instantiate an instance (ie `TurboQuantVectorSearch`) and call its methods
directly.


## What's in a unit test?

e2e tests are strict and behavioral of the full system. Unit tests are open ended, heavily mocked, and down 
to individual classes, functions, modules, tec

You're free to mock dependencies as needed more freely.

## Python testing practices

- use unittest.patch decorator for mocking
- use pytest fixtures as needed

## Co-authoring with the human

A human being may have working changes in this repo. Don't overwrite those working changes without asking.

## Brevity

Keep it brief and don't be too chatty as we're paying you by the token :)

## Pre-commit, etc

A pre-commit hook runs on commits. Fix the problems it finds before committing.

If the problem is in a test or check, not the actual code, flag to the human and propose a fix. Don't just 'fix tests' without approval.

# Architecture

As stated in the README, this command launches the command after --. It calls that command with --index to index the docs. And waits for the "READY" message. Then it issues queries to the command and collects results.

## Script One: preperation script

The `prepare` script referred to in the README has these tasks

### Embeddings generation

Then another module, embeddings, uses the [cheat-at-search embeddings utilities](https://github.com/softwaredoug/cheat-at-search/blob/main/cheat_at_search/embeddings.py) to create embeddings. This module requires a `passage_fn` param to construct an embedding. We should use the following:

```
def passage_fn(row):
    title = row.get("title")
    description = row.get("description", "")

    if title:
        return f"{title}\n\n{description}"
    return description
```

Basically, prepend the title / description.

This then outputs to the prepare's --index-out filepath

### Embeddings ground-truth generation

As part of the embeddings generation, we also need to generate true embedding rankings for each query in judgments. The embeddings module also have a `ground_truth` method.

The `ground_truth` method:

1. Take as input the in-memory embeddings from the previous step, take judgmetns

For each query in judgments, append to a single numpy array so that (dim 0 - query_id, dim1 - doc_id, dom2...dimN - embedding vector). Then for each query, compute computethe cosine similarity between the query and all documents. Then rank the documents by cosine similarity, and return a dict of query_id -> list of doc_ids.

    1. Generates a query embedding
    2. Compute true cosine-similarity (np.dot) via these two
    3. Concat a ranked set of N doc_ids

Output to prepare script's --queries-out filepath


### Index HDF5 output

The prepare script writes a portable HDF5 index containing aligned datasets:

```
doc_ids: UTF-8 document IDs
vectors: the numeric embedding matrix
```

The vectors are written with their original NumPy dtype; do not lower floating point precision during serialization.

### Queries HDF5 output

Holds query embeddings plus ranked ground truth document IDs.

Queries HDF5 contains aligned datasets:

```
query_ids: UTF-8 query IDs
vectors: query embedding matrix
ground_truth: ranked document IDs by query
```

Sort the HDF5 query rows by query ID and ground truth IDs by rank.

query_id is the query_id from the dataset judgments

## Benchmark script

Then we launch the benchmark script, which takes the prepared index and ground truth.

It runs as a single async loop with scheduled work, tracking and periodically reporting statistics.

It largely lives in vector_bench/search/*.py

### Launching the student command line tool

The student command line tool will be launched, in a different process. It will receive the 
embeddings HDF5 file, and the port to listen on. It will be expected to index the embeddings and then output "READY" to stdout.

Once READY occurs on stdout, the parent process then continues.

### Searching and computing recall and latency

Search is its own module, vector_bench.search, that will issue searches to a ready app and compute recall. It runs as a single async loop with scheduled work, tracking and periodically reporting statistics. This same loop might perform concurrent updates (see below)

We search by POST'ing in the body to a query endpoint expected.

The POST body will be form-encoded, with the following params:

http://localhost:<port>/query
query_id=<query_id>&vector=<comma_seperated_vector>

Once we search per query, we can compute recall@N by comparing the returned doc_ids to the ground truth doc_ids.

The proportion out of the retrieved N doc_ids out of true top N is the recall@N score.

We track latency as the time between sending the POST and receiving the response using perf_counter

Output to stdout in the format:

query_id,latency,recall@N

With final line average:

,average_latency,average_recall@N

### Concurrent queries

An argument 

--query-tick specifies how often to issue query batches in milliseconds. It defaults to 200. We send --query-count every --query-tick ms. query-tick must be a non-negative integer.
--query-count specifies how many queries to send every --query-tick ms. It defaults to 1. query-count must be a positive integer.

All concurrency (queries, and updates) should be done in a single asyncio event loop. Not with threads. We isssue them non-blocking.

### Benchmarking concurrent vector updates

It's useful to also benchmark concurrent uddates. By updates we mean modifications to the existing corpus, not appending new documents. This still somewhat simulates appending new documetns, as most vector DBs do delete-then-insert on updates.

Here's the user params for updates:

If --update-tick is specified, we perform a single update every --update-tick ms. If omitted no updates perfromed. update-tick must be an integer.
If --update-count is specified, we update --update-count vectors every update-tick. It defaults to 1 if not specified. update-count must be an integer.
If --update-procedure is specified, it gives how vectors should be updated. The supported options are currently "random" - create a random, normalized vector. And "tweak" - tweak the existing vector by adding a small number to a single dimension and normalizing.

It's possible the student application being benchmarked does not support updates. It may throw something like NotImplementedError or return an error HTTP status code. In that case, vector-bench should fail and less the user.

#### Update protocol

Updates are sent as `POST /update` requests with `Content-Type: application/octet-stream`.
The request body is a versioned binary payload:

```text
header: magic (4 bytes, "VBU1"), count (uint32), dimensions (uint32)
repeated count times: ID length (uint32), UTF-8 document ID bytes
count * dimensions little-endian IEEE-754 float32 values in row-major order
```

All integer fields are little-endian. The document IDs and vector rows are
positionally aligned. The response is an empty HTTP 200 response.

#### Update vectors never come from ground truth

To prevent needing to check if a ground truth vector leaves the top N ground truth for a query, we only mutate vectors that are not in the ground truth.

#### Updates *might* mutate ground truth

An update can mutate a query's ground truth. 

We never overwrite the ground truth on disk. But we will mutate the ground truth in memory.

Ground truth is synchronized through version. We'll know to not compute recall if version of an index when query was submitted does not match corresponding version of the index version when ground truth was computed 

Ground truth is only checked+updated after succesful update comes back from student application.

We update ground truth by dot-producting a vector to the query vector. We track also the similarity of the vector to the Nth ground truth vector for that query. If the similarity is greater than the Nth ground truth vector, we insert the updated vector into the ground truth and remove the Nth.

It's also possible something existing in the ground truth was updated, and would appear in a different rank, or out of the top N, that also needs to be considered.

#### Updates create versions

It's expected the student application, when it supports updates, will manage index versions

- an update increments the index version server side
- a successful update reports the current version from the student application to vector-bench
- when ground truth is recomputed, we update the version to track the version of the ground truth
- when vector-bench issues a query, we know the version of the ground truth at the time of search
- when recall is computed, if the local ground truth has same version as the version of the query when it was issued, we return a recall. 
   (If versions do not match, we ignore the results, recall returns None, and it does not count against the average recall)

### Terminating and cleanup

Once the search is complete, we terminate the student command line tool and cleanup any temporary files.


## Existing experiments + naive vector search for e2e testing

A variety of applications exist in the exps/ folder that hold specific vector search experiments.

One particular is a brute force 'naive' useful for e2e testing.

This naive application:

- Uses only the first N=60 dimensions provided
- Store a numpy array in memory
- Use dot product between the query-document when querying

It should follow the different command line interface requirements as specified in the README.md for student applications.

It also should act as a scaffold for the students during their training.

When testing this e2e, you can interact with this application directly. No need to call main.

Make the N dimensions used configurable via a command line param, this lets us test the student application with different dimensions and see if incleasing dimensions increases recall.
