
## Vector Bench

This is a set of tooling for benchmarking student vector search solutions.

It will take an application with index and search capabilities. It will index,
then it will search with the dataset queries, scoring recall and latency.

## Workshop slides

From the repository root, run `python -m http.server 8000`, then open
[localhost:8000/slides/](http://localhost:8000/slides/). No install or build step
is needed for the slides.

The published workshop is available at
[softwaredoug.github.io/vector-bench/slides/](https://softwaredoug.github.io/vector-bench/slides/).
GitHub Pages deploys it from `main` via the Pages workflow.

## The student's CLI

The student CLI works as follows:

```
cmd --documents --index <dataset.h5> --port 1234
```

The following is also acceptable:

```
cmd <dataset.h5> 1234 <results.csv>
```

The command outputs "READY" when the index is ready to accept queries.

At that point, its expected HTTP server at port 1234 can accept queries. The interface works via:

```
POST http://localhost:1234/query
query_id=<query_id>&vector=<comma_seperated_vector>
```

The optional `top_k` form field limits the response to that many rows, up to a
maximum of 50. If omitted, the server returns 50 rows.

The result:

CSV of 

```
rank,query_id,doc_id
```

Optionally the vector can be appended, and will be ignored in evaluation.


## Demo CLI

There's a silly CLI in this repo that does brute-force vector search to implement these requirements.

For local experiments, the demo scripts also support a non-HTTP test loop. It
loads the index, repeatedly searches a randomly selected corpus vector, and
stops with Ctrl+C:

```
naive-vector-search --index corpus.h5 --dimensions 60 --test --index-size 1000
```

`--test` enables the non-HTTP test loop. `--index-size N` indexes only the first
`N` corpus vectors and is available with or without `--test`.
Each result includes the index score and the true full-vector cosine similarity.

The option is available to scripts in `exps/` that use the shared launcher.


## Data prep CLI

A data prep task exists to construct embeddings + ground truth.

Why? To let us distribute index / ground truth with training without the student needing to embed everything. To avoid
keeping embeddings in memory during evaluation (hopefully only the student's own script needs to do this)

```
prepare --dataset wands --index-out corpus.h5 --queries-out queries.h5 --num-queries <N>
```

This prepares a portable HDF5 corpus of vectors to be indexed by the student's script and HDF5 query ground truth to replay. The project depends on `h5py` for this format.

Available datasets are `dougs_blog_data`, `wands`, and `msmarco`. WANDS is the medium-sized option between the blog dataset and MS MARCO passages.

The index HDF5 file contains:

```
doc_ids: one UTF-8 document ID per row
vectors: a two-dimensional numeric dataset aligned with doc_ids
```

The queries HDF5 file contains:

```
query_ids: one UTF-8 query ID per row
vectors: a two-dimensional numeric dataset aligned with query_ids
ground_truth: ranked document IDs, one row per query
```

The query rows are sorted by query ID and the ground truth columns are sorted by rank. Numeric datasets retain their original NumPy precision.

If --num-queries is specified, then only that many queries will be sampled from the dataset. Otherwise all queries will be used.


## Benchmark CLI

Benchmark CLI works as follows:

```
benchmark --index corpus.h5 --queries queries.h5 -- <student-cli>
```

Queries are sent in non-blocking batches from a single asyncio event loop.
`--query-tick` specifies the interval in milliseconds and defaults to 200;
`--query-count` specifies the batch size and defaults to 1:

```
benchmark --index corpus.h5 --queries queries.h5 \
  --query-tick 10 --query-count 4 -- <student-cli>
```

`--skip-on-backpressure` defaults to 20. When more than that many total
requests are outstanding, the next query or update tick is skipped.


Use `--rounds N` to repeat the workload and `--warmup-rounds M` to run and
ignore the first `M` rounds when reporting results. They default to one total
round and zero warmup rounds.

Updates can be scheduled alongside queries:

```
benchmark --index corpus.h5 --queries queries.h5 \
  --query-tick 20 --query-count 2 \
  --update-tick 100 --update-count 1 --update-procedure tweak \
  -- <student-cli>
```

Scheduled updates require `--query-tick`. Updates are sent as `POST /update`
requests with `Content-Type: application/octet-stream`. The binary body contains
a `VBU1` header, count and dimensions, length-prefixed UTF-8 document IDs, and
little-endian row-major `float32` vectors. IDs and vectors are positionally
aligned within one batch. Supported procedures are `none`, `random`, and
`tweak`. `none` sends the existing document vector without changing in-memory
ground truth.
