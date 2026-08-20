"""Benchmark batched GroundTruth updates against a large query set."""

from __future__ import annotations

import argparse
from time import perf_counter

import numpy as np

from vector_bench.search.ground_truth import GroundTruth


DEFAULT_QUERIES = 512
DEFAULT_TOP_K = 100
DEFAULT_DIMENSIONS = 1024
DEFAULT_UPDATES = 5000
DEFAULT_REPEATS = 3
DEFAULT_SEED = 7


def _normalized(values: np.ndarray) -> np.ndarray:
    return values / np.linalg.norm(values, axis=-1, keepdims=True)


def _fixture(
    query_count: int,
    top_k: int,
    dimensions: int,
    update_count: int,
    seed: int,
) -> tuple[
    np.ndarray,
    list[str],
    list[str],
    np.ndarray,
    np.ndarray,
    dict[str, list[str]],
    np.ndarray,
    list[str],
]:
    rng = np.random.default_rng(seed)
    queries = _normalized(rng.normal(size=(query_count, dimensions))).astype(np.float32)

    ground_truth_vects = np.empty(
        (query_count, top_k, dimensions),
        dtype=np.float32,
    )
    ground_truth_doc_ids: dict[str, list[str]] = {}
    corpus_doc_ids = []
    corpus_vectors = []
    for query_index, query in enumerate(queries):
        candidates = _normalized(
            query + rng.normal(scale=0.25, size=(top_k, dimensions))
        ).astype(np.float32)
        order = np.argsort(-(candidates @ query), kind="stable")
        ground_truth_vects[query_index] = candidates[order]
        ground_truth_doc_ids[f"q{query_index}"] = [
            f"q{query_index}-doc{rank}" for rank in range(top_k)
        ]
        corpus_doc_ids.extend(ground_truth_doc_ids[f"q{query_index}"])
        corpus_vectors.extend(candidates[order])
    extra_vectors = _normalized(
        rng.normal(size=(update_count, dimensions))
    ).astype(np.float32)
    corpus_doc_ids.extend(f"extra-doc-{index}" for index in range(update_count))
    corpus_vectors.extend(extra_vectors)

    updates = _normalized(
        queries[0] + rng.normal(scale=0.02, size=(update_count, dimensions))
    ).astype(np.float32)
    update_doc_ids = corpus_doc_ids[:update_count]
    query_ids = [f"q{index}" for index in range(query_count)]
    return (
        queries,
        query_ids,
        corpus_doc_ids,
        np.asarray(corpus_vectors, dtype=np.float32),
        ground_truth_vects,
        ground_truth_doc_ids,
        updates,
        update_doc_ids,
    )


def run_benchmark(
    query_count: int = DEFAULT_QUERIES,
    top_k: int = DEFAULT_TOP_K,
    dimensions: int = DEFAULT_DIMENSIONS,
    update_count: int = DEFAULT_UPDATES,
    repeats: int = DEFAULT_REPEATS,
    seed: int = DEFAULT_SEED,
) -> list[float]:
    """Run the update benchmark and return elapsed seconds per repetition."""
    fixture = _fixture(
        query_count,
        top_k,
        dimensions,
        update_count,
        seed,
    )
    (
        queries,
        query_ids,
        corpus_doc_ids,
        corpus_vectors,
        _initial_vects,
        initial_doc_ids,
        updates,
        update_doc_ids,
    ) = fixture
    elapsed_seconds = []

    for _ in range(repeats):
        ground_truth = GroundTruth(
            queries,
            query_ids,
            corpus_doc_ids,
            corpus_vectors.copy(),
            initial_doc_ids,
            top_k,
        )
        started = perf_counter()
        ground_truth.update(
            "random",
            np.random.default_rng(seed),
            update_count,
        )
        elapsed_seconds.append(perf_counter() - started)

        if not ground_truth.ranked_doc_ids("q0"):
            raise AssertionError("ground truth ranking is empty")

    return elapsed_seconds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=int, default=DEFAULT_QUERIES)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--dimensions", type=int, default=DEFAULT_DIMENSIONS)
    parser.add_argument("--updates", type=int, default=DEFAULT_UPDATES)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    elapsed_seconds = run_benchmark(
        query_count=args.queries,
        top_k=args.top_k,
        dimensions=args.dimensions,
        update_count=args.updates,
        repeats=args.repeats,
        seed=args.seed,
    )
    median_seconds = float(np.median(elapsed_seconds))
    print(f"queries={args.queries} top_k={args.top_k} dimensions={args.dimensions}")
    print(f"updates={args.updates} repeats={args.repeats} seed={args.seed}")
    print(
        f"update_seconds={','.join(f'{value:.6f}' for value in elapsed_seconds)}"
    )
    print(f"median_update_seconds={median_seconds:.6f}")
    print(f"updates_per_second={args.updates / median_seconds:.1f}")
    print(f"microseconds_per_update={median_seconds * 1_000_000 / args.updates:.2f}")


if __name__ == "__main__":
    main()
