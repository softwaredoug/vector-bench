"""Query a ready student application and calculate recall and latency."""

from __future__ import annotations

import csv
import asyncio
import sys
from collections.abc import Sequence
from time import perf_counter
from typing import TextIO
from urllib.parse import urlencode
import numpy as np

from .runner import StudentProcess

MAX_TOP_K = 50


def search(
    student: StudentProcess,
    query_ids: Sequence[str],
    query_vectors: np.ndarray,
    ground_truth: dict[str, list[str]],
    top_k: int,
    output: TextIO | None = None,
    query_tick: int = -1,
    query_count: int = 1,
    doc_ids: Sequence[str] | None = None,
    doc_vectors: np.ndarray | None = None,
    update_tick: int | None = None,
    update_count: int = 1,
    update_procedure: str | None = None,
    rounds: int = 1,
    warmup_rounds: int = 0,
    verbose: str | None = None,
) -> None:
    """Run all judged queries and print per-query and average metrics."""
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")
    if query_tick < -1:
        raise ValueError("query_tick must be -1 or greater")
    if query_count <= 0:
        raise ValueError("query_count must be greater than zero")
    if update_tick is not None and update_tick < 0:
        raise ValueError("update_tick must be zero or greater")
    if update_tick is not None and query_tick < 0:
        raise ValueError("update_tick requires scheduled queries")
    if update_count <= 0:
        raise ValueError("update_count must be greater than zero")
    if update_tick is not None and (not doc_ids or doc_vectors is None):
        raise ValueError("Document IDs and vectors are required for updates")
    if update_tick is not None and update_procedure not in {"none", "random", "tweak"}:
        raise ValueError("update_procedure must be none, random, or tweak")
    if rounds <= 0:
        raise ValueError("rounds must be greater than zero")
    if warmup_rounds < 0 or warmup_rounds >= rounds:
        raise ValueError("warmup_rounds must be between zero and rounds - 1")
    top_k = min(top_k, MAX_TOP_K)
    if len(query_ids) != len(query_vectors):
        raise ValueError("Query IDs and vectors must have the same length")

    repeated_query_ids = list(query_ids) * rounds
    repeated_query_vectors = np.tile(query_vectors, (rounds, 1))
    results = asyncio.run(
        _run_queries(
            student.port,
            repeated_query_ids,
            repeated_query_vectors,
            ground_truth,
            top_k,
            query_tick,
            query_count,
            doc_ids,
            doc_vectors,
            update_tick,
            update_count,
            update_procedure,
            warmup_rounds * len(query_ids),
            verbose,
        )
    )

    stream = output or sys.stdout
    for query_id, latency, recall in results:
        print(f"{query_id},{latency},{recall}", file=stream)

    average_latency = sum(result[1] for result in results) / len(results)
    average_recall = sum(result[2] for result in results) / len(results)
    print(f",{average_latency},{average_recall}", file=stream)


async def _run_queries(
    port: int,
    query_ids: Sequence[str],
    query_vectors: np.ndarray,
    ground_truth: dict[str, list[str]],
    top_k: int,
    query_tick: int,
    query_count: int,
    doc_ids: Sequence[str] | None,
    doc_vectors: np.ndarray | None,
    update_tick: int | None,
    update_count: int,
    update_procedure: str | None,
    warmup_queries: int = 0,
    verbose: str | None = None,
) -> list[tuple[str, float, float]]:
    """Schedule queries and updates from one timer/completion event loop."""
    loop = asyncio.get_running_loop()
    benchmark_started = perf_counter()
    queries = iter(zip(query_ids, query_vectors))
    query_exhausted = False
    results: list[tuple[str, float, float]] = []
    update_latencies: list[float] = []
    in_flight = {}
    next_query_due = loop.time()
    next_update_due = loop.time()
    query_number = 0
    update_number = 0
    next_summary_due = loop.time() + 5
    rng = np.random.default_rng()
    vectors_by_doc_id = (
        dict(zip(doc_ids, np.asarray(doc_vectors))) if doc_ids and doc_vectors is not None else {}
    )
    query_vectors_by_id = {
        str(query_id): query_vector
        for query_id, query_vector in zip(query_ids, query_vectors)
    }
    ground_truth_thresholds = (
        _ground_truth_thresholds(
            query_vectors_by_id, ground_truth, vectors_by_doc_id, top_k
        )
        if update_tick is not None and update_procedure != "none"
        else {}
    )
    query_tick_seconds = query_tick / 1000
    update_tick_seconds = update_tick / 1000 if update_tick is not None else None

    if query_tick < 0:
        for query_number, (query_id, query_vector) in enumerate(queries):
            query_id, latency, recall = await _query(
                port,
                query_id,
                query_vector,
                ground_truth.get(str(query_id), [])[:top_k],
                top_k,
            )
            measured = query_number >= warmup_queries
            if measured:
                results.append((query_id, latency, recall))
            if verbose in {"query", "all"}:
                _log_result(
                    query_id,
                    latency,
                    recall,
                    results,
                    benchmark_started,
                    measured=measured,
                    query_number=query_number + 1,
                )
            elif loop.time() >= next_summary_due:
                _log_summary(
                    results, update_latencies, benchmark_started, None
                )
                next_summary_due += 5
        if verbose is None:
            _log_summary(results, update_latencies, benchmark_started, None)
        return results

    while True:
        now = loop.time()
        if not query_exhausted and now >= next_query_due:
            for _ in range(query_count):
                try:
                    query_id, query_vector = next(queries)
                except StopIteration:
                    query_exhausted = True
                    break
                task = asyncio.create_task(
                    _query(
                        port,
                        query_id,
                        query_vector,
                        ground_truth.get(str(query_id), [])[:top_k],
                        top_k,
                    )
                )
                in_flight[task] = (
                    "query",
                    query_number >= warmup_queries,
                    query_number + 1,
                )
                query_number += 1
            next_query_due += query_tick_seconds

        query_pending = not query_exhausted or any(
            kind == "query" for kind, _, _ in in_flight.values()
        )
        if (
            update_tick_seconds is not None
            and query_pending
            and now >= next_update_due
        ):
            assert doc_ids is not None
            for _ in range(update_count):
                doc_id, vector = _make_update(
                    doc_ids, vectors_by_doc_id, update_procedure, rng
                )
                task = asyncio.create_task(_update(port, doc_id, vector))
                in_flight[task] = (
                    "update",
                    query_number >= warmup_queries,
                    update_number + 1,
                )
                update_number += 1
            next_update_due += update_tick_seconds

        if not in_flight:
            if query_exhausted:
                break
            deadlines = [next_query_due]
            if verbose is None:
                deadlines.append(next_summary_due)
            await asyncio.sleep(max(0, min(deadlines) - loop.time()))
            continue

        deadlines = [next_query_due] if not query_exhausted else []
        if update_tick_seconds is not None and query_pending:
            deadlines.append(next_update_due)
        if verbose is None:
            deadlines.append(next_summary_due)
        timeout = max(0, min(deadlines) - loop.time()) if deadlines else None
        done, _ = await asyncio.wait(
            set(in_flight), timeout=timeout, return_when=asyncio.FIRST_COMPLETED
        )
        for task in done:
            kind, measured, operation_number = in_flight.pop(task)
            if kind == "query":
                query_id, latency, recall = task.result()
                if measured:
                    results.append((query_id, latency, recall))
                if verbose in {"query", "all"}:
                    _log_result(
                        query_id,
                        latency,
                        recall,
                        results,
                        benchmark_started,
                        in_flight,
                        measured=measured,
                        query_number=operation_number,
                    )
            else:
                doc_id, vector, latency = task.result()
                vectors_by_doc_id[doc_id] = vector
                if update_procedure != "none":
                    _update_ground_truth(
                        query_vectors_by_id,
                        ground_truth,
                        vectors_by_doc_id,
                        ground_truth_thresholds,
                        doc_id,
                        top_k,
                    )
                if measured:
                    update_latencies.append(latency)
                if verbose in {"updates", "all"}:
                    _log_update(
                        operation_number,
                        latency,
                        update_latencies,
                        benchmark_started,
                        in_flight,
                        measured,
                    )
        if verbose is None and loop.time() >= next_summary_due:
            _log_summary(results, update_latencies, benchmark_started, in_flight)
            next_summary_due += 5
    if verbose is None:
        _log_summary(results, update_latencies, benchmark_started, in_flight)
    return results


def _log_result(
    query_id: str,
    latency: float,
    recall: float,
    results: list[tuple[str, float, float]],
    benchmark_started: float,
    in_flight=None,
    measured: bool = True,
    query_number: int | None = None,
) -> None:
    if measured:
        average_latency = sum(result[1] for result in results) / len(results)
        average_recall = sum(result[2] for result in results) / len(results)
    else:
        average_latency = None
        average_recall = None
    _log_operation(
        "Query",
        query_number if query_number is not None else len(results),
        latency,
        [result[1] for result in results],
        benchmark_started,
        in_flight,
        recall=(recall, average_recall),
        average_latency=average_latency,
    )


def _log_summary(
    results: list[tuple[str, float, float]],
    update_latencies: list[float],
    benchmark_started: float,
    in_flight,
) -> None:
    """Print rolling query and update statistics when detail logs are off."""
    elapsed = perf_counter() - benchmark_started
    pending_queries, pending_updates = _pending_counts(in_flight)
    query_latency = (
        f"{sum(result[1] for result in results) / len(results):.6f}s"
        if results
        else "N/A"
    )
    update_latency = (
        f"{sum(update_latencies) / len(update_latencies):.6f}s"
        if update_latencies
        else "N/A"
    )
    qps = len(results) / elapsed if elapsed else 0.0
    ups = len(update_latencies) / elapsed if elapsed else 0.0
    print(
        f"Summary: queries={len(results)} avg_query_latency={query_latency} "
        f"qps={qps:.2f}, updates={len(update_latencies)} "
        f"avg_update_latency={update_latency} ups={ups:.2f}, "
        f"pq={pending_queries} pu={pending_updates}",
        file=sys.stderr,
    )


def _pending_counts(in_flight) -> tuple[int, int]:
    """Count unfinished query and update tasks."""
    if in_flight is None:
        return 0, 0
    return (
        sum(
            kind == "query" and not task.done()
            for task, (kind, _, _) in in_flight.items()
        ),
        sum(
            kind == "update" and not task.done()
            for task, (kind, _, _) in in_flight.items()
        ),
    )


def _log_update(
    update_number: int,
    latency: float,
    latencies: list[float],
    benchmark_started: float,
    in_flight,
    measured: bool,
) -> None:
    """Log one update using the same operation format as queries."""
    _log_operation(
        "Update",
        update_number,
        latency,
        latencies,
        benchmark_started,
        in_flight,
        average_latency=(sum(latencies) / len(latencies) if measured else None),
    )


def _log_operation(
    operation: str,
    operation_number: int,
    latency: float,
    measured_latencies: list[float],
    benchmark_started: float,
    in_flight,
    recall: tuple[float, float | None] | None = None,
    average_latency: float | None = None,
) -> None:
    """Print a consistent completion line for query and update operations."""
    elapsed = perf_counter() - benchmark_started
    pending_queries = sum(
        kind == "query" and not task.done()
        for task, (kind, _, _) in in_flight.items()
    ) if in_flight is not None else 0
    pending_updates = sum(
        kind == "update" and not task.done()
        for task, (kind, _, _) in in_flight.items()
    ) if in_flight is not None else 0
    rolling_latency = (
        f"{average_latency:.6f}s" if average_latency is not None else "N/A"
    )
    rate_name = "qps" if operation == "Query" else "ups"
    line = (
        f"{operation_number:04d} -- {operation}: "
        f"latency={latency:.6f}s ({rolling_latency}), "
        f"{rate_name}={operation_number / elapsed if elapsed else 0.0:.2f} "
        f"pq={pending_queries} pu={pending_updates}"
    )
    if recall is not None:
        current_recall, rolling_recall = recall
        rolling_recall_text = (
            f"{rolling_recall:.4f}" if rolling_recall is not None else "N/A"
        )
        line += (
            f" recall={current_recall:.4f} "
            f"({rolling_recall_text})"
        )
    print(line, file=sys.stderr)


async def _query(
    port: int,
    query_id: str,
    query_vector: np.ndarray,
    expected_doc_ids: Sequence[str],
    top_k: int,
) -> tuple[str, float, float]:
    """Run one query and calculate its latency and recall."""
    retrieved_doc_ids, latency = await _post_query(
        port, query_id, query_vector, top_k=top_k
    )
    recall = _recall(retrieved_doc_ids[:top_k], expected_doc_ids)
    return query_id, latency, recall


def _make_update(
    doc_ids: Sequence[str],
    vectors_by_doc_id: dict[str, np.ndarray],
    procedure: str | None,
    rng: np.random.Generator,
) -> tuple[str, np.ndarray]:
    """Create one normalized vector update for a randomly selected document."""
    doc_id = str(doc_ids[int(rng.integers(len(doc_ids)))])
    current = vectors_by_doc_id[doc_id]
    if procedure == "none":
        vector = current.astype(np.float32, copy=True)
    elif procedure == "random":
        vector = rng.normal(size=current.shape).astype(np.float32)
    else:
        vector = current.astype(np.float32, copy=True)
        vector[int(rng.integers(len(vector)))] += 0.01
    if procedure != "none":
        norm = np.linalg.norm(vector)
        if norm:
            vector /= norm
    return doc_id, vector


async def _update(
    port: int, doc_id: str, vector: np.ndarray
) -> tuple[str, np.ndarray, float]:
    """Send one vector update and return it after a successful response."""
    latency = await _post_update(port, doc_id, vector)
    return doc_id, vector, latency


def _ground_truth_thresholds(
    query_vectors_by_id: dict[str, np.ndarray],
    ground_truth: dict[str, list[str]],
    vectors_by_doc_id: dict[str, np.ndarray],
    top_k: int,
) -> dict[str, float]:
    """Calculate each query's current top-k inclusion threshold."""
    thresholds = {}
    for query_id, query_vector in query_vectors_by_id.items():
        ranked_ids = ground_truth.get(query_id, [])[:top_k]
        thresholds[query_id] = (
            min(
                float(np.dot(query_vector, vectors_by_doc_id[doc_id]))
                for doc_id in ranked_ids
            )
            if len(ranked_ids) == top_k
            else -np.inf
        )
    return thresholds


def _update_ground_truth(
    query_vectors_by_id: dict[str, np.ndarray],
    ground_truth: dict[str, list[str]],
    vectors_by_doc_id: dict[str, np.ndarray],
    thresholds: dict[str, float],
    updated_doc_id: str,
    top_k: int,
) -> None:
    """Apply a successful update to the in-memory judged rankings."""
    updated_vector = vectors_by_doc_id[updated_doc_id]
    for query_id, query_vector in query_vectors_by_id.items():
        ranked_ids = ground_truth.get(query_id, [])[:top_k]
        if not ranked_ids:
            continue
        updated_score = float(np.dot(query_vector, updated_vector))
        if (
            updated_doc_id not in ranked_ids
            and updated_score <= thresholds.get(query_id, -np.inf)
        ):
            continue
        scores = {
            doc_id: float(np.dot(query_vector, vectors_by_doc_id[doc_id]))
            for doc_id in ranked_ids
        }
        scores[updated_doc_id] = updated_score
        ranked_ids = sorted(
            scores, key=scores.__getitem__, reverse=True
        )[:top_k]
        ground_truth[query_id] = ranked_ids
        thresholds[query_id] = (
            scores[ranked_ids[-1]] if len(ranked_ids) == top_k else -np.inf
        )


async def _post_query(
    port: int, query_id: str, query_vector: np.ndarray, top_k: int
) -> tuple[list[str], float]:
    """POST one form-encoded query and parse returned document IDs."""
    body = urlencode(
        {
            "query_id": query_id,
            "vector": ",".join(str(value) for value in query_vector),
            "top_k": str(top_k),
        }
    ).encode()
    response_body, latency = await _post_form(port, "/query", body)
    rows = csv.reader(response_body.decode().splitlines())

    return [row[2] for row in rows if len(row) >= 3], latency


async def _post_update(port: int, doc_id: str, vector: np.ndarray) -> float:
    """POST one form-encoded vector update."""
    body = urlencode(
        {"doc_id": doc_id, "vector": ",".join(str(value) for value in vector)}
    ).encode()
    _, latency = await _post_form(port, "/update", body)
    return latency


async def _post_form(port: int, path: str, body: bytes) -> tuple[bytes, float]:
    """POST a form body and return the successful response body."""
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    request = (
        f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
        f"Content-Type: application/x-www-form-urlencoded\r\n"
        f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n"
    ).encode() + body
    try:
        started = perf_counter()
        writer.write(request)
        await writer.drain()
        response = await reader.read()
        latency = perf_counter() - started
    finally:
        writer.close()
        await writer.wait_closed()
    headers, _, response_body = response.partition(b"\r\n\r\n")
    if not headers.startswith(b"HTTP/1.1 200") and not headers.startswith(b"HTTP/1.0 200"):
        raise RuntimeError(headers.split(b"\r\n", 1)[0].decode())
    return response_body, latency


def _recall(retrieved_doc_ids: Sequence[str], expected_doc_ids: Sequence[str]) -> float:
    """Calculate top-k recall as overlap divided by true top-k count."""
    if not expected_doc_ids:
        return 0.0
    return len(set(retrieved_doc_ids) & set(expected_doc_ids)) / len(expected_doc_ids)
