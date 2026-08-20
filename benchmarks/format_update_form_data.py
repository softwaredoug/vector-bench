"""Benchmark formatting a large vector update request body."""

from __future__ import annotations

import argparse
from time import perf_counter

import numpy as np

from vector_bench.search.vectors_client import _format_update_form_data


DEFAULT_UPDATES = 10_000
DEFAULT_DIMENSIONS = 1_024
DEFAULT_REPEATS = 3
DEFAULT_SEED = 7


def run_benchmark(
    updates: int = DEFAULT_UPDATES,
    dimensions: int = DEFAULT_DIMENSIONS,
    repeats: int = DEFAULT_REPEATS,
    seed: int = DEFAULT_SEED,
) -> list[float]:
    """Return formatter elapsed seconds for each repetition."""
    rng = np.random.default_rng(seed)
    vectors = list(rng.normal(size=(updates, dimensions)).astype(np.float32))
    doc_ids = [f"doc-{index}" for index in range(updates)]
    elapsed_seconds = []
    body_length = None

    for _ in range(repeats):
        started = perf_counter()
        body = _format_update_form_data(doc_ids, vectors)
        elapsed_seconds.append(perf_counter() - started)
        if body_length is None:
            body_length = len(body)
        elif len(body) != body_length:
            raise AssertionError("formatter output size changed between repetitions")

    return elapsed_seconds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=DEFAULT_UPDATES)
    parser.add_argument("--dimensions", type=int, default=DEFAULT_DIMENSIONS)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    elapsed_seconds = run_benchmark(
        updates=args.updates,
        dimensions=args.dimensions,
        repeats=args.repeats,
        seed=args.seed,
    )
    median_seconds = float(np.median(elapsed_seconds))
    print(f"updates={args.updates} dimensions={args.dimensions}")
    print(f"repeats={args.repeats} seed={args.seed}")
    print(f"format_seconds={','.join(f'{value:.6f}' for value in elapsed_seconds)}")
    print(f"median_format_seconds={median_seconds:.6f}")
    print(f"updates_per_second={args.updates / median_seconds:.1f}")


if __name__ == "__main__":
    main()
