"""Compare text and binary representations for vector update payloads.

The binary formats in this sandbox are not compatible with the current
application/x-www-form-urlencoded update API. They show the potential benefit
of changing that protocol.
"""

from __future__ import annotations

import argparse
import zlib
from time import perf_counter
from typing import Callable
from urllib.parse import quote_plus

import numpy as np

from exps.update_protocol import decode_updates, encode_updates


DEFAULT_UPDATES = 10_000
DEFAULT_DIMENSIONS = 1_024
DEFAULT_REPEATS = 3
DEFAULT_SEED = 7


def _legacy_form_data(doc_ids: list[str], vectors: list[np.ndarray]) -> bytes:
    fields = []
    for doc_id, vector in zip(doc_ids, vectors):
        fields.append(f"doc_id={quote_plus(doc_id, safe='')}")
        fields.append(f"vector={','.join(str(value) for value in vector)}")
    return "&".join(fields).encode()


def _binary_data(doc_ids: list[str], vectors: list[np.ndarray]) -> bytes:
    return encode_updates(doc_ids, vectors)


def _compressed(data: Callable[[], bytes]) -> bytes:
    return zlib.compress(data(), level=1)


def _check_binary_round_trip(
    body: bytes, doc_ids: list[str], vectors: list[np.ndarray]
) -> None:
    actual_ids, actual_vectors = decode_updates(body)
    assert actual_ids == doc_ids
    np.testing.assert_array_equal(actual_vectors, np.asarray(vectors))


def run_benchmark(
    updates: int = DEFAULT_UPDATES,
    dimensions: int = DEFAULT_DIMENSIONS,
    repeats: int = DEFAULT_REPEATS,
    seed: int = DEFAULT_SEED,
) -> dict[str, tuple[float, int]]:
    """Return median serialization time and payload size for each format."""
    rng = np.random.default_rng(seed)
    vectors = list(rng.normal(size=(updates, dimensions)).astype(np.float32))
    doc_ids = [f"doc-{index}" for index in range(updates)]
    formats: dict[str, Callable[[], bytes]] = {
        "legacy-form-decimal": lambda: _legacy_form_data(doc_ids, vectors),
        "binary-vbu1": lambda: _binary_data(doc_ids, vectors),
        "binary-zlib-1": lambda: _compressed(lambda: _binary_data(doc_ids, vectors)),
        "form-zlib-1": lambda: _compressed(lambda: _legacy_form_data(doc_ids, vectors)),
    }
    results = {}

    for name, formatter in formats.items():
        elapsed_seconds = []
        body = b""
        for _ in range(repeats):
            started = perf_counter()
            body = formatter()
            elapsed_seconds.append(perf_counter() - started)
        if name == "binary-vbu1":
            _check_binary_round_trip(body, doc_ids, vectors)
        results[name] = (float(np.median(elapsed_seconds)), len(body))

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=DEFAULT_UPDATES)
    parser.add_argument("--dimensions", type=int, default=DEFAULT_DIMENSIONS)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    results = run_benchmark(
        updates=args.updates,
        dimensions=args.dimensions,
        repeats=args.repeats,
        seed=args.seed,
    )
    print(f"updates={args.updates} dimensions={args.dimensions}")
    print(f"repeats={args.repeats} seed={args.seed}")
    for name, (seconds, size) in results.items():
        print(
            f"{name}: seconds={seconds:.6f} payload_mb={size / 1_000_000:.2f}"
        )


if __name__ == "__main__":
    main()
