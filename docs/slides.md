# Slides for vector database class

As this repo supports "Build Your Own Vector Database" training (https://maven.com/softwaredoug/vectordb)

We'll bootstrap a pure HTML site called 'slides' under the slides/ folder

It should be runnable by students with almost no experience. But they should
be able to run a simple `python -m http.server` command to serve the slides locally.

It should be organized so each entry in exps/ has a corresponding slide deck in slides/ with the same name.

## PHilosophy - more visual storyboards than paragraphs of text

It's intended less as 'slides' and animated storyboard / animation explaining the concepts educationally as outlined below. Each slide often will introduce a new concept by modifying previous slide slightly.

I don't want a lot of verbosity. These are slides. I want animation of diagrams. That's the advantage of slides. Think in terms of visual storytelling, not it terms of prose. So for example maybe we start with a piece of code. One slide we say "Here's some code" and a little block with some psuedoced inside. Then the next slide we say "ok lets measure it" and we might put it in a harness that can measure latency, perhaps diagraming a web request with very few words, just wrapping it with arrows. And then we do another slide that's ok we should be able to attache an agent now.

THINK IN TERMS OF STORYBOARDS AND DIAGRAMS! not paragraphs / words.

Below we will describe slides in terms of storyboards, animations to see, and linguistic descriptions of
visual layout

## Styling

Slides should be a single page with navigation at the bottom.

For design inspiration, use
https://relevancefactory.com/let-s-build-a-search-relevance-factory-dec-2026/

In particular, as a design vocabulary

- code annotations - use numbered callouts as in chapter 18 of the reference deck; keep the code itself plain, without flashing or shaded line highlights
- animations - use the same behavior as at the relevance factory slides
- navigation - use the same slide navigation at the bottom
- scroll behavior - the behavior where a scroll navigates down to the next slide

Use the reference deck’s warm paper, sage diagrams, and dark green code panels.
The display, body, and mono fonts are served locally so the slides work offline.

One difference, is we need a top level index to walk through everything.

Below will describe sections (which should be individual HTML pages) and slides
(the actual slides).

## Navigation

A single back/forward navigation appears on the very bottom. Back steps to the
previous animation tick, or the previous slide when already at its first tick.
Forward steps to the next animation tick, then advances to the next slide after
the final tick. Navigating to a slide anchor and refreshing both reset that
slide's animation to its first tick.

https://relevancefactory.com/let-s-build-a-search-relevance-factory-dec-2026/

Give each slide a title, and a name in navigation. Navigating to the slide should change
the URL bar to that anchor.

## Animations

Animations have clear, discrete step by step actions that convey something important to the domain.

Animations advance only when the bottom forward control is used. They do not
autoplay and there is no separate play control.


## Concrete examples

People gravitate towards concrete examples, not abstract ones. When illustrating an idea, use very specific
examples.

IE for a query you can use "what is paris?"
and for documents simple passages like

- Paris is a city in France, the seat of the gov't
- London sits on the Thames river and is home to St. Paul's Cathedral
- Stockholm is known for its beautiful archipelago


## Code doesn't have to actually run or be complete

We are sketching python psuedocode, it doesn't literally have to run

Annotation style like here - https://relevancefactory.com/let-s-build-a-search-relevance-factory-dec-2026/#chapter-18


## 3D vector viualizations

We may need to see some scattered 3D examples of vector spaces to 
understand how different techniques work.

So be prepared to create a 3D graph as needed.


# Index page

An index page navigating to the sections with an intro

https://maven.com/softwaredoug/vectordb

# Section 0 - WTF is a vector?

- [WTF is a vector?](../slides/what-is-a-vector.html#vectors-in-space): plot
  “What is Paris?” and six passages in 3D. Highlight the Paris cluster and
  contrast it with the more distant anatomy passages.
- [The same points, as numbers](../slides/what-is-a-vector.html#read-the-embeddings):
  show the exact three coordinates from the plot in a table. Reveal ellipses
  for additional dimensions, then rename `x, y, z` as `d₁, d₂, d₃` to show the
  full vector notation. MiniLM uses 384 dimensions; some models use thousands.
- [Embed a query](../slides/what-is-a-vector.html#embed-a-query): turn “What is
  the capital of Paris?” into a vector in the same dimensions as the passages.
- [Scan the database](../slides/what-is-a-vector.html#scan-the-database):
  compare the query vector to rows one by one. Show only a few example rows
  with an ellipsis for the millions in between.
- [A vector is a 1D array](../slides/what-is-a-vector.html#represent-a-vector):
  create one with `np.array` and show its shape.
- [Indexed vectors make a matrix](../slides/what-is-a-vector.html#index-vectors-in-a-matrix):
  stack the passage embeddings into a 2D NumPy array, one vector per row.

# Section 1 - Getting oriented

Follow one small city corpus through preparation and benchmark startup. The
vectors and scores in the diagrams are illustrative; the terminal commands run
against `dougs_blog_data`.

## Slide 1 - [Embed the corpus](../slides/getting-oriented.html#embed-the-corpus)

- Left: a two-column `ID | Passage` table with Paris (`0`), London (`1`), and Stockholm (`2`).
- Middle: MiniLM (`sentence-transformers/all-MiniLM-L6-v2`), producing 384 numbers per passage. Show just the first few values.
- Right: an initially empty `corpus.h5` table. For each document: select the row → embed the passage → append its ID and vector. Keep the earlier rows visible as the corpus grows.

## Slide 2 - [Compute ground truth](../slides/getting-oriented.html#compute-ground-truth)

- Left: query `0`, “What is Paris?”, and query `1`, “Which city sits on the Thames?” Embed both with the same MiniLM model.
- Middle: for each query, score all three full document vectors by dot product, then rank the scores and keep the best two. In this illustrative example, Paris ranks first for query `0`; London ranks first for query `1`.
- Right: append each query ID, its vector, and its ranked document IDs to `queries.h5`. Show `[0, 1]` for query `0` and `[1, 0]` for query `1`, with both rows visible at the end. The matching document vectors themselves stay in `corpus.h5`.

## Slide 3 - [Build the student index](../slides/getting-oriented.html#start-the-index)

```sh
uv run vector-bench \
  --index corpus.h5 \
  --queries queries.h5 \
  --top-k 2 \
  -- naive-vector-search
```

- Left: show the exact `corpus.h5` output table from slide 1, with document IDs `0`, `1`, and `2` and their vectors.
- Middle: Vector Bench launches `naive-vector-search` with `corpus.h5`. Step through loading each full vector from the file into the student's in-memory `VectorIndex`.
- Right: only after indexing completes, the student prints `READY` to stdout. Underneath, diagram the two-way document ID ↔ row lookup and the 3 × 384 `float32` matrix inside `VectorIndex`. Vector Bench keeps `queries.h5` for replay on slide 4; it is not an input to indexing.

## Slide 4 - [Run the benchmark](../slides/getting-oriented.html#run-the-benchmark)

- Continue the same run after `READY`. For each query, send the saved vector,
  query ID, and `top_k=2` to `POST /query`. Time the request through receipt of
  the student's ranked CSV.
- Compare returned and exact document IDs. Query `0` returns `[1, 0]` in
  4 ms: both expected IDs are present, so recall is 100% despite the order.
  Query `1` returns `[1, 2]` in 6 ms: only one expected ID is present, so recall
  is 50%.
- Finish with the illustrative averages: 75% recall@2 and 5 ms latency.

## Slide 5 - [Meet VectorIndex](../slides/getting-oriented.html#prefix-truncation)

Show just the `VectorIndex` scaffold from `exps/naive_search.py`, with blank `index` and `query` methods. This is the prefix-truncation variant, not the full-vector baseline from slide 4.

## Slide 6 - [Index the vector prefixes](../slides/getting-oriented.html#index-with-truncation)

- Expand `index`. Draw a loop around each code block and reveal a numbered note beside it, as in chapter 18 of the reference deck. Cover matrix allocation, slicing each document vector, and keeping IDs aligned with matrix rows.
- Use the same city documents. Keep just two coordinates in the sketch (the implementation defaults to 100): Paris starts `[0.12, −0.08, …]` and is stored as `[0.12, −0.08]`.

## Slide 7 - [Search the vector prefixes](../slides/getting-oriented.html#query-with-truncation)

- Expand `query` with the same numbered callouts. Slice the query to the same width, dot-product it against every stored row, pick the top two scores, then map row positions back to document IDs.
- For “Which city sits on the Thames?”, the two-coordinate search returns `[2, 1]` (Stockholm, London) instead of the exact `[1, 0]` (London, Paris): 50% recall@2.

# Part 1 - Quantizations + Dimensionality Reduction

These technique decks are separate pages named after their corresponding
`exps/` scripts. PCA, binary quantization, product quantization, and TurboQuant
have visualization and annotated code slides; the remaining links are placeholders.


## [Principal Component Analysis](../slides/pca.html) (`pca`)

### [Find the directions of greatest variance](../slides/pca.html#find-the-components)

- Start with a centered 3D vector cloud in a tilted, flattened ellipsoid.
- Draw PC1 through the mean along the direction of greatest variance.
- Keep PC1 visible and draw PC2 along the direction of greatest variance
  perpendicular to PC1.

### [Project a vector](../slides/pca.html#project-a-vector)

- Pick one vector from the same cloud and show its original coordinates `[a, b, c]`.
- Project onto the PC1–PC2 plane and draw the two contributions: `n · PC1 + m · PC2`.
- Store just `[n, m]`, the coordinates of that approximation in the PCA basis.

### [Compute the principal components](../slides/pca.html#compute-pca)

- Walk through `pca()` in `exps/pca.py` with numbered code callouts.
- Focus on the covariance matrix (how dimensions vary together) and its
  eigenvectors (directions) and eigenvalues (variance along each direction).
- Sort by decreasing variance and return the top component columns and the mean.

### [Index with PCA](../slides/pca.html#index-with-pca)

- Fit PCA on the first `num_samples` documents, then project every document
  onto the retained axes. Keep IDs aligned with rows and save the basis.

### [Query with PCA](../slides/pca.html#query-with-pca)

- Project the query with the saved basis, score all reduced document rows
  by dot product, and map the top-scoring rows back to document IDs.

## [Centered binary quantization](../slides/binaryquant.html) (`binaryquant`)

### [Cut the cloud with hyperplanes](../slides/binaryquant.html#binary-hyperplanes)

- Reuse the tilted 3D ellipsoid of centered vectors from the PCA slides.
- Reveal three projection hyperplanes through the center, one at a time.
- Mark each hyperplane’s positive side with a normal arrow.

### [Turn one vector into bits](../slides/binaryquant.html#binary-hash)

- Normalize one vector and draw its ray from the cloud’s center.
- Start with no hyperplanes visible. For each bit, show only the current plane
  without its normal arrow. Draw a dotted perpendicular from the vector tip to
  the plane, with a `+` or `−` at its midpoint to mark the vector’s side.
  Append a `1` or `0`, keeping the previous bits visible.
- Finish with a small binary hash. Explain that a real index uses many more bits.

### [Compute the same bits](../slides/binaryquant.html#binary-hash-table)

- Keep the same unit vector, `v₁`, on the left. Introduce the three unit
  hyperplane normals in the middle, one per step. On the right, show each dot
  product (bounded by −1 and 1) and turn its sign into the corresponding bit,
  keeping the earlier rows visible.

### [Build document signatures](../slides/binaryquant.html#binary-index-bits)

- Center each vector, take signs of coordinates and random projections, then
  pack the bits into one stored signature.

### [Encode and search a query](../slides/binaryquant.html#binary-query-bits)

- Reuse the corpus mean and projection matrix to produce the query signature.

### [Compare signatures](../slides/binaryquant.html#binary-hamming-search)

- XOR each document signature with the query, count differing bits, and rank
  by smallest Hamming distance.

## [Product Quantization](../slides/productquant.html) (`productquant`)

### [Group nearby vectors](../slides/productquant.html#pq-find-clusters)

- Reuse the oblong 3D vector cloud, color nearby vectors as clusters, and reveal
  a codebook containing one centroid per cluster.

### [Replace a vector with one code](../slides/productquant.html#pq-assign-codes)

- Link example vectors to their nearest codebook centroids.

### [Encode the first three coordinates](../slides/productquant.html#pq-first-subvector)

- Start with one 6D vector and slice dimensions 0–2.
- Reveal codebook A, then replace those three values with code A₁ while leaving
  dimensions 3–5 intact.

### [Encode the remaining coordinates](../slides/productquant.html#pq-second-subvector)

- Keep A₁, slice dimensions 3–5, and reveal codebook B.
- Replace the final three values with B₂; the compact representation is `[A₁, B₂]`.

### [Train a codebook for each slice](../slides/productquant.html#pq-train-codebooks)

- Reshape training vectors into equal-sized subvectors and fit an independent
  K-means codebook for each subspace.

### [Encode each document](../slides/productquant.html#pq-encode-documents)

- Predict the nearest centroid ID in each codebook and store one integer code
  per subvector.

### [Build query-to-centroid lookups](../slides/productquant.html#pq-query-lookup)

- Split the query the same way and dot it with every centroid in each codebook.

### [Score and rank documents](../slides/productquant.html#pq-rank-documents)

- Use each stored code to select a lookup score, sum across subvectors, and
  return the highest-scoring document IDs.

## [TurboQuant](../slides/turboquant.html) (`turboquant`)

### [Find the high-variance coordinate](../slides/turboquant.html#turbo-before-table)

- Show a table of the same 3D vectors with dim 0 (x) varying much more than y or z.
- Call out that preserving the fine differences in this coordinate takes more bits.

### [Project onto the x-axis](../slides/turboquant.html#turbo-x-axis)

- Show the same elongated vector cloud aligned with x.
- Drop many vectors onto x₀ to make its wide coordinate spread visible.

### [Randomly rotate the coordinates](../slides/turboquant.html#turbo-rotate)

- Compare the same ellipsoid before and after a random orthogonal rotation.
- Show x₀ variance falling while y and z rise; total variance stays the same,
  but is now shared more evenly across coordinates.

### [Compare the rotated coordinates](../slides/turboquant.html#turbo-after-table)

- Return to the table with the same vector IDs after rotation.
- Highlight the more balanced coordinate variances and the easier quantization.

### [Build a random rotation](../slides/turboquant.html#turbo-random-bases)

- Generate a Gaussian matrix and use QR decomposition to produce an orthogonal
  rotation. Also make the random projection matrix.

### [Rotate documents and compute their mean](../slides/turboquant.html#turbo-rotate-corpus)

- Apply the same rotation to every document and accumulate the mean in rotated
  coordinates.

### [Pack document signatures](../slides/turboquant.html#turbo-pack-documents)

- Subtract the rotated mean, take signs of coordinates and random projections,
  then pack the bits into the index.

### [Hash and search a query](../slides/turboquant.html#turbo-query-search)

- Apply the saved rotation and mean, build the matching query signature, then
  rank documents by XOR/popcount Hamming distance.

## [Scalar int8 quantization](../slides/int8quant.html) (`int8quant`)

Show floating-point coordinates scaled and rounded into signed 8-bit values;
compare memory use and approximate dot-product ranking.

## [Lloyd–Max scalar quantization / Remex](../slides/remex.html) (`remex`)

Show uneven value ranges mapped through quantization boundaries to compact
codes, then compare approximate scores with the original values.

## [Random-projection hashing](../slides/random_projections.html) (`random_projections`)

Animate random hyperplanes turning a vector into a bit signature, then compare
two signatures by counting differing bits.

## [PCA + TurboQuant](../slides/pca_turboquant.html) (`pca_turboquant`)

First reduce the vector with PCA, then apply centered binary and
random-projection encoding. Contrast the compact representation with the
information discarded at each stage.

# Part 2 - HNSW, step by step

Build a graph-based retrieval strategy in four stages. Each step adds one idea
to the previous one, ending with a two-layer HNSW-style search.

## Step 1 · [Greedy proximity-graph walk](../slides/greedy_graph.html) (`greedy_graph`)

- [Turn the cloud into a graph](../slides/greedy_graph.html#build-the-graph):
  reuse the oblong 3D cloud. Reveal batches of reciprocal links from each
  arriving vector to its two closest earlier vectors until the graph is connected.
- [Take the best next hop](../slides/greedy_graph.html#walk-the-graph):
  replay one random entry for “What is Paris?” Score only the current node's
  neighbors, highlight the winner, and keep a trail of improving hops. This
  run reaches the best match and stops when no neighbor scores higher.
- Follow with annotated [construction](../slides/greedy_graph.html#index-with-a-graph)
  and [search](../slides/greedy_graph.html#query-with-a-graph) sketches.
  The implementation uses up to ten earlier neighbors by dot product rather than
  two by distance, and ranks distinct endpoints from many random starts.

## Step 2 · [Graph beam search](../slides/graph_bfs.html) (`graph_bfs`)

Start with [a greedy wrong turn](../slides/graph_bfs.html#greedy-wrong-turn).
Replay the same entry and first hop from the medulla passage to the Thames for
“What is Paris?”. This time, greedy takes the Seine branch and gets stuck at
Rouen. Reveal the branch that started with a lower score but would have led to
Paris.

On [Keep an exploration frontier](../slides/graph_bfs.html#explore-the-frontier),
put the queue on the left and replay the fork on the same graph. Expand the
front of the queue and append up to two highest-scoring unseen neighbors to the
back. The Seine branch can run dry without losing the path to Paris. This is a
FIFO teaching sketch; `beam_search()` in the experiment uses a bounded heap.

On [Complete exploration](../slides/graph_bfs.html#traverse-from-medulla), keep
the five highest-scoring candidates. Slide incoming candidates into their ranked
spots and let displaced bottom rows slip below the queue with their scores.

Follow the diagrams with annotated code:

- [Seed a bounded frontier](../slides/graph_bfs.html#seed-the-beam): score the
  starting nodes, keep up to `ef`, and mark them seen.
- [Expand, score, and prune](../slides/graph_bfs.html#expand-the-beam): collect
  unseen neighbors from the retained nodes, keep the best scores in the heap,
  and stop when there are no new candidates.
- [Use the beam to build and search](../slides/graph_bfs.html#use-the-beam): find
  links for an arriving document or return `top_k` matches for a query.

## Step 3 · [Degree-limited proximity graph](../slides/graph_trimmed.html) (`graph_trimmed`)

Open with [All those links take RAM](../slides/graph_trimmed.html#links-eat-ram).
Replay the greedy graph build on the left. On the right, count both stored
neighbor IDs for each edge and send an increasingly panicked emoji past an
illustrative RAM budget.

Before the graph-search insertion, show [Brute force checks every node](../slides/graph_trimmed.html#brute-force-insertion).
Move the arriving vector's marker all over the dense graph as it compares
against each existing vector. Count all `N` comparisons before landing on
the nearest neighbor.

Then show [Insertion is a search](../slides/graph_trimmed.html#insertion-is-a-search).
Use “Paris museums” as the query on the partially built graph. Starting at
Thames, move the query marker through the graph as the frontier expands. Only
after the search ends, place the new node and connect it to the top `M`
candidates (three in the diagram).

Follow the diagrams with two annotated sketches of what changes from Step 2:

- [Same search, fewer links](../slides/graph_trimmed.html#connect-with-a-cap):
  reuse beam search, then cap both the new node and the existing nodes it links
  to. Distinguish search width `ef` from stored degree `M`.
- [Which links survive?](../slides/graph_trimmed.html#trim-neighbor-lists):
  score overfull lists from each node’s point of view and keep its top `M`.
  Show why the resulting links can be one-way and why a useful bridge can be lost.

## Step 4 · [Two-layer HNSW-style graph search](../slides/hnsw.html) (`hnsw`)

Open with [Add a shortcut layer](../slides/hnsw.html#add-a-shortcut-layer).
Start with the greedy graph already drawn. Lift a small subset of the same
nodes into an upper layer, then reveal links that skip base-layer hops.

On [Interstate first, local roads last](../slides/hnsw.html#interstate-and-surface-roads),
start with a connected map of Western US interstates and major cities. Drive
a little car down I-5 from Seattle to Portland, then zoom into the Pearl
District and use surface streets to reach Powell’s Books. The interstate is
the upper graph; neighborhood streets are the base graph.

Show the HNSW insertion pattern in two steps:

- [Walk the upper graph](../slides/hnsw.html#walk-the-upper-graph): use “Paris
  museums” as the query and follow improving probes with a one-node frontier.
  The best probe, Louvre, gives the entry point below.
- [Start lower, closer to the answer](../slides/hnsw.html#insert-from-a-better-entry):
  seed the wider base frontier at Louvre, refine the search, then attach the
  new node to the top `M` neighbors.
- [This node gets promoted](../slides/hnsw.html#promote-a-new-node): keep those
  base links in place. Show a sample draw under the experiment’s 10% threshold,
  then lift a copy into the upper graph and connect it to Louvre.
- [Search high, finish low](../slides/hnsw.html#search-both-layers): use the
  completed graph to answer “What is Montmartre?” Greedy search reaches the
  promoted “Paris museums” probe, then base-layer beam search finds Montmartre,
  which is not in the upper graph.

This handoff is the general HNSW insertion pattern. The two-layer teaching
experiment uses the upper-to-base handoff at query time; its base insertion
starts at a fixed node, and a random subset of inserts also join the probe graph.

Finish with annotated code:

- [Build a sparse upper graph](../slides/hnsw.html#add-probes): the upper layer
  is a small subset of base-row IDs; this implementation promotes about 10% of
  inserts.
- [Connect a probe to its best neighbor](../slides/hnsw.html#connect-probes):
  greedily find an upper neighbor, store a probe-list position as the edge,
  then trim the probe adjacency lists.
- [Greedy above, beam below](../slides/hnsw.html#search-upper-then-base): run
  `greedy_search` on `vectors[probes]`, map the winning probe position back to
  a base-row ID, then seed the existing `beam_search` on the full graph.

## [Filtered graph search / ACORN-style](../slides/acorn.html) (`hnsw_filtered`)

- [Filter by source](../slides/acorn.html#filter-the-graph): use article metadata
  to ask for news only. [Post-filtering](../slides/acorn.html#filter-empties-the-beam)
  leaves just one eligible article in the five-slot beam.
- [Inspect two hops](../slides/acorn.html#two-hop-expansion): read through an
  ineligible node without adding it to the beam. [Replay on the same graph](../slides/acorn.html#keep-the-beam-eligible)
  to find five matching candidates with the same beam width.
- Walk through [candidate expansion](../slides/acorn.html#filter-during-expansion)
  and [query routing](../slides/acorn.html#wire-the-filtered-query) in the
  ACORN-style experiment, including its simulated filter mask and unfiltered seed.

# Part 3 - Cluster-based vector search

Use learned centroids to organize vectors, route queries to promising groups,
or represent vectors compactly.

## [Inverted-file clustering / IVF](../slides/ivf.html) (`ivf`)

- [Find the centroids](../slides/ivf.html#ivf-train): reuse the tilted 3D cloud.
  Seed three centers, assign by distance, move to the group means, and show
  the converged K-means partition.
- [One inverted list per centroid](../slides/ivf.html#ivf-partition): turn
  document-to-centroid labels into centroid-to-row lists. Keep full vectors.
- [Route first. Score second.](../slides/ivf.html#ivf-route): route “What is
  Paris?” by Euclidean distance to the centroids, then rank documents in the
  nearest partition by full-vector dot product.
- [More probes, fewer misses](../slides/ivf.html#ivf-probes): open one, two,
  then all three lists for the same query. Compare vectors scored and recall@3
  against the full scan. The second list recovers the best match.
- Walk through [`ClusterIndex.index`](../slides/ivf.html#ivf-index-code) and
  [`ClusterIndex.query`](../slides/ivf.html#ivf-query-code). The experiment fits
  ten centroids and probes one. It filters an aligned label array instead of
  storing explicit posting lists.

## Additional retrieval references

### [Exact brute-force search](../slides/naive.html) (`naive`)

Score the full corpus as a baseline, rank the results, and establish the recall
and latency reference point.

### [Lucene KNN](../slides/pylucene.html) (`pylucene`)

Follow vectors into a Lucene KNN index and query it through the library API;
use it as a comparison with the hand-built retrieval structures.
