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

- code anotations - use the same animated highlight style as seen in the relevance factory slides
- animations - use the same behavior as at the relevance factory slides
- navigation - use the same slide navigation at the bottom
- scroll behavior - the behavior where a scroll navigates down to the next slide

One difference, is we need a top level index to walk through everything.

Below will describe sections (which should be individual HTML pages) and slides
(the actual slides).

## Navigation

A slide navigation appears on the very bottom.

https://relevancefactory.com/let-s-build-a-search-relevance-factory-dec-2026/

Give each slide a title, and a name in navigation. Navigating to the slide should change
the URL bar to that anchor.

## Animations

Animations have clear, discrete step by step actions that convey something important to the domain.

Put the animation controls at the bottom right, as in the reference deck.

Animation controls should be subtle and unobtrusive. Literally just play / pause / fwd  / back. Barely visible, but accessible for anyone that wants to stop and explore.

All animations should default start as paused, and assume we will hit fwd / back on animation. Unless told otherwise they should not autoplay.


## Concrete examples

People gravitate towards concrete examples, not abstract ones. When illustrating an idea, use very specific
examples.

IE for a query you can use "what is paris?"
and for documents simple passages like

- Paris is a city in France, the seat of the gov't
- London sits on the Thames river and is home to St. Paul's Cathedral
- Stockholm is known for its beautiful archipelago


# Index page

An index page navigating to the sections with an intro

https://maven.com/softwaredoug/vectordb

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
- Middle: for each query, score all three document vectors by cosine similarity, then rank the scores and keep the best two. Paris ranks first for query `0`; London ranks first for query `1`.
- Right: append each query ID, its vector, and its ranked document IDs to `queries.h5`. Show `[0, 1]` for query `0` and `[1, 0]` for query `1`, with both rows visible at the end.

## Slide 3 - [Start the student index](../slides/getting-oriented.html#start-the-index)

```sh
uv run vector-bench \
  --index corpus.h5 \
  --queries queries.h5 \
  --top-k 2 \
  -- naive-vector-search
```

Step through startup: Vector Bench loads `queries.h5` → launches the student
CLI as a separate process → the student loads document vectors `0`, `1`, and
`2` from `corpus.h5` → the student prints `READY` to stdout so Vector Bench can
start sending queries.

## Slide 4 - [Run the benchmark](../slides/getting-oriented.html#run-the-benchmark)

- Continue the same run after `READY`. For each query, send the saved vector,
  query ID, and `top_k=2` to `POST /query`. Time the request through receipt of
  the student's ranked CSV.
- Compare returned and exact document IDs. Query `0` returns `[1, 0]` in
  4 ms: both expected IDs are present, so recall is 100% despite the order.
  Query `1` returns `[1, 2]` in 6 ms: only one expected ID is present, so recall
  is 50%.
- Finish with the illustrative averages: 75% recall@2 and 5 ms latency.
