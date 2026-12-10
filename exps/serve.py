"""Shared HTTP and HDF5 plumbing for standalone search applications."""

import argparse
import csv
import signal
import os
from time import perf_counter
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from pathlib import Path
from typing import Protocol, cast
from urllib.parse import parse_qs

import h5py
import numpy as np

from vector_protocol import decode_updates

MAX_TOP_K = 50
TEST_UPDATE_INTERVAL = 20
TEST_UPDATE_BATCH_SIZE = 1000
_query_csv_generation_seconds = 0.0
_query_csv_generation_count = 0


class Index(Protocol):
    """Interface required by the standalone search server."""

    @staticmethod
    def index(
        doc_ids: h5py.Dataset,
        vectors: h5py.Dataset,
    ) -> "Index":
        ...

    def query(
        self, query_vector: np.ndarray, top_k: int | None = MAX_TOP_K
    ) -> list[tuple[int, str, float]]:
        ...


class UpdatableIndex(Protocol):
    """Optional interface for indexes that support vector updates."""

    def update(self, doc_ids: list[str], vectors: list[np.ndarray]) -> None:
        ...


@contextmanager
def datasets(path: Path) -> Generator[tuple[h5py.Dataset, h5py.Dataset], None, None]:
    """Open the document IDs and vectors in an HDF5 index."""
    with h5py.File(path, "r") as index_file:
        doc_id_dataset = index_file["doc_ids"]
        vector_dataset = index_file["vectors"]
        if not isinstance(doc_id_dataset, h5py.Dataset) or not isinstance(
            vector_dataset, h5py.Dataset
        ):
            raise ValueError("Expected 'doc_ids' and 'vectors' datasets in HDF5 file")
        yield doc_id_dataset, vector_dataset


def load_index(
    index_type: type[Index], index_path: Path, index_size: int | None = None
) -> Index:
    """Load HDF5 data and build an index using the supplied class."""
    with datasets(index_path) as (doc_ids, vectors):
        if index_size is not None:
            doc_ids = cast(h5py.Dataset, doc_ids[:index_size])
            vectors = cast(h5py.Dataset, vectors[:index_size])
        return index_type.index(doc_ids, vectors)


def test_index(
    index_type: type[Index],
    index_path: Path,
    index_size: int | None = None,
) -> None:
    """Continuously query the index with randomly selected corpus vectors."""
    with datasets(index_path) as (doc_ids, vectors):
        if index_size is not None:
            doc_ids = cast(h5py.Dataset, doc_ids[:index_size])
            vectors = cast(h5py.Dataset, vectors[:index_size])

        index = index_type.index(doc_ids, vectors)
        vectors_by_doc_id = {
            (doc_id.decode() if isinstance(doc_id, bytes) else str(doc_id)): vector
            for doc_id, vector in zip(doc_ids, vectors)
        }
        random_generator = np.random.default_rng()
        update = getattr(index, "update", None)
        query_number = 0
        stop_requested = False

        def request_stop(_signum, _frame):
            nonlocal stop_requested
            stop_requested = True

        print("TEST MODE: press Ctrl+C to stop", flush=True)
        previous_sigint = signal.signal(signal.SIGINT, request_stop)
        try:
            while not stop_requested:
                query_number += 1

                if callable(update) and query_number % TEST_UPDATE_INTERVAL == 0:
                    update_doc_ids = []
                    update_vectors = []
                    for _ in range(TEST_UPDATE_BATCH_SIZE):
                        update_index = random_generator.integers(len(vectors))
                        update_doc_id = doc_ids[update_index]
                        if isinstance(update_doc_id, bytes):
                            update_doc_id = update_doc_id.decode()
                        update_vector = random_generator.normal(size=vectors.shape[1])
                        update_vector = update_vector.astype(np.float32)
                        update_norm = np.linalg.norm(update_vector)
                        if update_norm:
                            update_vector /= update_norm
                        update_doc_ids.append(update_doc_id)
                        update_vectors.append(update_vector)
                        vectors_by_doc_id[update_doc_id] = update_vector
                    update(update_doc_ids, update_vectors)
                    print(
                        f"update_count={len(update_doc_ids)}",
                        flush=True,
                    )

                vector_index = random_generator.integers(len(vectors))
                query_doc_id = doc_ids[vector_index]
                if isinstance(query_doc_id, bytes):
                    query_doc_id = query_doc_id.decode()
                vector = vectors_by_doc_id[query_doc_id]
                results = index.query(vector, top_k=MAX_TOP_K)
                scored_results = []
                query_norm = np.linalg.norm(vector)
                for rank, doc_id, score in results:
                    document_vector = vectors_by_doc_id[doc_id]
                    document_norm = np.linalg.norm(document_vector)
                    cosine = (
                        float(np.dot(vector, document_vector) / (query_norm * document_norm))
                        if query_norm and document_norm
                        else 0.0
                    )
                    scored_results.append((rank, doc_id, score, cosine))
                print(
                    f"query={query_number} query_doc_id={query_doc_id} "
                    f"results={scored_results}",
                    flush=True,
                )
        finally:
            signal.signal(signal.SIGINT, previous_sigint)
            print("Test mode stopped", flush=True)


def make_query_handler(index: Index):
    """Create an HTTP handler with access to the in-memory document index."""

    class QueryHandler(BaseHTTPRequestHandler):
        """Handle query requests and optional vector updates."""

        def do_POST(self):  # noqa: N802 - required by BaseHTTPRequestHandler
            if self.path not in {"/query", "/update"}:
                self.send_error(404, "Only POST /query and POST /update are supported")
                return
            if self.path == "/update" and not callable(getattr(index, "update", None)):
                self.send_error(501, "This index does not support updates")
                return

            doc_id = ""
            doc_ids: list[str] = []
            vectors: list[np.ndarray] = []
            query_id = ""
            query_vector = np.empty(0, dtype=np.float32)
            top_k = MAX_TOP_K
            try:
                request_length = int(self.headers["Content-Length"])
                request_body = self.rfile.read(request_length)
                if self.path == "/update":
                    if self.headers.get_content_type() != "application/octet-stream":
                        raise ValueError(
                            "updates require Content-Type application/octet-stream"
                        )
                    doc_ids, vectors = decode_updates(request_body)
                else:
                    fields = parse_qs(request_body.decode())
                    query_vector = np.asarray(
                        [float(value) for value in fields["vector"][0].split(",")],
                        dtype=np.float32,
                    )
                    query_id = fields["query_id"][0]
                    top_k = min(int(fields.get("top_k", [MAX_TOP_K])[0]), MAX_TOP_K)
                    if top_k <= 0:
                        raise ValueError("top_k must be greater than zero")
            except (KeyError, TypeError, ValueError) as error:
                self.send_error(400, str(error))
                return

            if self.path == "/update":
                try:
                    cast(UpdatableIndex, index).update(doc_ids, vectors)
                except NotImplementedError:
                    self.send_error(501, "This index does not support updates")
                    return
                except (KeyError, ValueError) as error:
                    self.send_error(400, str(error))
                    return
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            output = StringIO()
            generation_started = perf_counter()
            writer = csv.writer(output, lineterminator="\n")
            for rank, doc_id, _score in index.query(query_vector, top_k=top_k):
                writer.writerow([rank, query_id, doc_id])

            response = output.getvalue().encode()
            global _query_csv_generation_seconds, _query_csv_generation_count
            _query_csv_generation_count += 1
            _query_csv_generation_seconds += perf_counter() - generation_started
            self.send_response(200)
            self.send_header("Content-Type", "text/csv")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

    return QueryHandler


def serve(index_type: type[Index], argv: Sequence[str] | None = None) -> None:
    """Load an index class, start its HTTP server, and serve query requests."""
    parser = argparse.ArgumentParser(prog="naive-vector-search")
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--port", type=int)
    parser.add_argument(
        "--index-size",
        type=int,
        help="index only the first N documents",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="continuously query random vectors instead of starting an HTTP server",
    )
    args = parser.parse_args(argv)

    if args.index_size is not None and args.index_size <= 0:
        parser.error("--index-size must be greater than zero")
    if args.test:
        test_index(
            index_type,
            args.index,
            index_size=args.index_size,
        )
        return
    if args.port is None:
        parser.error("the following arguments are required: --port")

    index = load_index(index_type, args.index, index_size=args.index_size)
    print("Inedx loaded")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_query_handler(index))

    try:
        print("READY", flush=True)
        server.serve_forever()
    finally:
        server.server_close()
        if os.environ.get("VECTOR_BENCH_QUERY_TIMING") and _query_csv_generation_count:
            print(
                "Query CSV generation total: "
                f"{_query_csv_generation_seconds:.6f}s over {_query_csv_generation_count} responses",
                flush=True,
            )
