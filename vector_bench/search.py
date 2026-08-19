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
) -> None:
    """Run all judged queries and print per-query and average metrics."""
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")
    if query_tick < -1:
        raise ValueError("query_tick must be -1 or greater")
    if query_count <= 0:
        raise ValueError("query_count must be greater than zero")
    top_k = min(top_k, MAX_TOP_K)
    if len(query_ids) != len(query_vectors):
        raise ValueError("Query IDs and vectors must have the same length")

    results = asyncio.run(
        _run_queries(
            student.port,
            query_ids,
            query_vectors,
            ground_truth,
            top_k,
            query_tick,
            query_count,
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
) -> list[tuple[str, float, float]]:
    """Schedule query batches on one event loop and collect completions."""
    benchmark_started = perf_counter()
    tasks = []
    queries = iter(zip(query_ids, query_vectors))

    if query_tick < 0:
        results = []
        total_recall = 0.0
        total_latency = 0.0
        for query_id, query_vector in queries:
            query_id, latency, recall = await _query(
                port,
                query_id,
                query_vector,
                ground_truth.get(str(query_id), [])[:top_k],
                top_k,
            )
            results.append((query_id, latency, recall))
            total_recall += recall
            total_latency += latency
            num_queries_run = len(results)
            elapsed = perf_counter() - benchmark_started
            print(
                f"{num_queries_run} -- Query {query_id}: "
                f"latency={latency:.6f}s ({total_latency / num_queries_run:.6f}s), "
                f"qps={num_queries_run / elapsed if elapsed else 0.0:.2f}, "
                f"recall={recall:.4f} ({total_recall / num_queries_run:.4f})",
                file=sys.stderr,
            )
        return results

    while True:
        batch = []
        for _ in range(query_count if query_tick >= 0 else 1):
            try:
                query_id, query_vector = next(queries)
            except StopIteration:
                break
            batch.append(
                asyncio.create_task(
                    _query(
                        port,
                        query_id,
                        query_vector,
                        ground_truth.get(str(query_id), [])[:top_k],
                        top_k,
                    )
                )
            )
        if not batch:
            break
        tasks.extend(batch)
        await asyncio.sleep(query_tick / 1000)

    results = []
    total_recall = 0.0
    total_latency = 0.0
    for task in asyncio.as_completed(tasks):
        query_id, latency, recall = await task
        results.append((query_id, latency, recall))
        total_recall += recall
        total_latency += latency
        num_queries_run = len(results)
        elapsed = perf_counter() - benchmark_started
        print(
            f"{num_queries_run} -- Query {query_id}: "
            f"latency={latency:.6f}s ({total_latency / num_queries_run:.6f}s), "
            f"qps={num_queries_run / elapsed if elapsed else 0.0:.2f}, "
            f"recall={recall:.4f} ({total_recall / num_queries_run:.4f})",
            file=sys.stderr,
        )
    return results


async def _query(
    port: int,
    query_id: str,
    query_vector: np.ndarray,
    expected_doc_ids: Sequence[str],
    top_k: int,
) -> tuple[str, float, float]:
    """Run one query and calculate its latency and recall."""
    started = perf_counter()
    retrieved_doc_ids = await _post_query(port, query_id, query_vector, top_k=top_k)
    latency = perf_counter() - started
    recall = _recall(retrieved_doc_ids[:top_k], expected_doc_ids)
    return query_id, latency, recall


async def _post_query(
    port: int, query_id: str, query_vector: np.ndarray, top_k: int
) -> list[str]:
    """POST one form-encoded query and parse returned document IDs."""
    body = urlencode(
        {
            "query_id": query_id,
            "vector": ",".join(str(value) for value in query_vector),
            "top_k": str(top_k),
        }
    ).encode()
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    request = (
        f"POST /query HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
        f"Content-Type: application/x-www-form-urlencoded\r\n"
        f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n"
    ).encode() + body
    try:
        writer.write(request)
        await writer.drain()
        response = await reader.read()
    finally:
        writer.close()
        await writer.wait_closed()
    headers, _, response_body = response.partition(b"\r\n\r\n")
    if not headers.startswith(b"HTTP/1.1 200") and not headers.startswith(b"HTTP/1.0 200"):
        raise RuntimeError(headers.split(b"\r\n", 1)[0].decode())
    rows = csv.reader(response_body.decode().splitlines())
    return [row[2] for row in rows if len(row) >= 3]


def _recall(retrieved_doc_ids: Sequence[str], expected_doc_ids: Sequence[str]) -> float:
    """Calculate top-k recall as overlap divided by true top-k count."""
    if not expected_doc_ids:
        return 0.0
    return len(set(retrieved_doc_ids) & set(expected_doc_ids)) / len(expected_doc_ids)
