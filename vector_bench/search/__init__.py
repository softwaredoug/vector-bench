"""Query a ready student application and calculate recall and latency."""
from __future__ import annotations

import asyncio
import sys
from collections.abc import Sequence
from time import perf_counter
from typing import TextIO
import numpy as np
from .vectors_client import VectorsClient

from ..runner import StudentProcess

MAX_TOP_K = 50


def search(
    student: StudentProcess,
    query_ids: Sequence[str],
    query_vectors: np.ndarray,
    ground_truth: dict[str, list[str]],
    top_k: int,
    output: TextIO | None = None,
    query_tick: int = 200,
    query_count: int = 1,
    doc_ids: Sequence[str] | None = None,
    doc_vectors: np.ndarray | None = None,
    update_tick: int | None = None,
    update_count: int = 1,
    update_procedure: str | None = None,
    skip_on_backpressure: int = 20,
    rounds: int = 1,
    warmup_rounds: int = 0,
    verbose: str | None = None,
) -> None:
    """Run all judged queries and print per-query and average metrics."""
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")
    if query_tick < 0:
        raise ValueError("query_tick must be zero or greater")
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
    if skip_on_backpressure < 0:
        raise ValueError("skip_on_backpressure must be zero or greater")
    if rounds <= 0:
        raise ValueError("rounds must be greater than zero")
    if warmup_rounds < 0 or warmup_rounds >= rounds:
        raise ValueError("warmup_rounds must be between zero and rounds - 1")
    top_k = min(top_k, MAX_TOP_K)
    if len(query_ids) != len(query_vectors):
        raise ValueError("Query IDs and vectors must have the same length")

    repeated_query_ids = list(query_ids) * rounds
    repeated_query_vectors = np.tile(query_vectors, (rounds, 1))
    loop = SearchBenchmarkLoop(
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
        skip_on_backpressure,
        warmup_rounds * len(query_ids),
        verbose,
    )
    asyncio.run(loop.run())

    # Results are reported through the live and final stderr summaries.


class SearchBenchmarkLoop:
    """Own and run the asynchronous query/update benchmark loop."""

    def __init__(
        self,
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
        skip_on_backpressure: int,
        warmup_queries: int,
        verbose: str | None,
    ) -> None:
        self.vectors_client = VectorsClient(ip_addr="127.0.0.1", port=port)
        self.query_ids = list(query_ids)
        self.query_vectors = np.asarray(query_vectors, dtype=np.float32)
        self.ground_truth = ground_truth
        self.top_k = top_k
        self.query_tick_seconds = query_tick / 1000
        self.query_count = query_count
        self.doc_ids = doc_ids
        self.update_tick_seconds = (
            update_tick / 1000 if update_tick is not None else None
        )
        self.update_count = update_count
        self.update_procedure = update_procedure
        self.skip_on_backpressure = skip_on_backpressure
        self.warmup_queries = warmup_queries
        self.verbose = verbose
        self.query_exhausted = False
        self.query_index = 0
        self.results: list[tuple[str, float, float]] = []
        self.update_latencies: list[float] = []
        self.stats_results: list[tuple[str, float, float]] = []
        self.stats_update_latencies: list[float] = []
        self.stats_update_documents = 0
        self.stats_query_drifts: list[float] = []
        self.stats_update_drifts: list[float] = []
        self.update_documents_completed = 0
        self.warmup_pending = set()
        self.warmup_complete = warmup_queries == 0
        self.in_flight = {}
        self.query_number = 0
        self.update_number = 0
        self.next_query_due = 0.0
        self.next_update_due = 0.0
        self.next_summary_due = 0.0
        self.bpq_skips = 0
        self.bpu_skips = 0
        self.benchmark_started = 0.0
        self.rng = np.random.default_rng()
        self.vectors_by_doc_id = (
            dict(zip(doc_ids, np.asarray(doc_vectors)))
            if doc_ids and doc_vectors is not None
            else {}
        )
        unique_query_vectors = {}
        for query_id, query_vector in zip(query_ids, query_vectors):
            unique_query_vectors.setdefault(str(query_id), query_vector)
        self.ground_truth_query_ids = np.asarray(
            list(unique_query_vectors), dtype=object
        )
        self.ground_truth_queries = np.asarray(
            list(unique_query_vectors.values()), dtype=np.float32
        )
        if update_tick is not None and update_procedure != "none":
            self.ground_truth_scores = _ground_truth_scores(
                self.ground_truth_query_ids,
                self.ground_truth_queries,
                ground_truth,
                self.vectors_by_doc_id,
                top_k,
            )
            self.ground_truth_thresholds: np.ndarray = _ground_truth_thresholds(
                self.ground_truth_query_ids,
                self.ground_truth_queries,
                ground_truth,
                self.vectors_by_doc_id,
                top_k,
            )
        else:
            self.ground_truth_scores = np.empty((0, 0), dtype=np.float32)
            self.ground_truth_thresholds = np.empty(0, dtype=np.float32)

    async def run(self) -> list[tuple[str, float, float]]:
        """Run the benchmark until every query and update has completed."""
        loop = asyncio.get_running_loop()
        self.benchmark_started = perf_counter()
        self.next_query_due = loop.time()
        self.next_update_due = loop.time()
        self.next_summary_due = loop.time() + 10

        while True:
            now = loop.time()
            self._schedule_due_queries(now)
            query_pending = self._query_pending()
            self._schedule_due_updates(now, query_pending)

            if not self.in_flight:
                if self.query_exhausted:
                    break
                await asyncio.sleep(self._sleep_duration(loop.time()))
                continue

            timeout = self._completion_timeout(loop.time(), query_pending)
            done, _ = await asyncio.wait(
                set(self.in_flight),
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            self._process_completed(done)
            if self.verbose is None and loop.time() >= self.next_summary_due:
                _log_summary(
                    self.stats_results,
                    self.stats_update_latencies,
                    self.stats_update_documents,
                    self.stats_query_drifts,
                    self.stats_update_drifts,
                    self.benchmark_started,
                    self.in_flight,
                    bpq_skips=self.bpq_skips,
                    bpu_skips=self.bpu_skips,
                    warmup=not self.warmup_complete,
                )
                self.next_summary_due += 10

        _log_summary(
            self.stats_results,
            self.stats_update_latencies,
            self.stats_update_documents,
            self.stats_query_drifts,
            self.stats_update_drifts,
            self.benchmark_started,
            self.in_flight,
            bpq_skips=self.bpq_skips,
            bpu_skips=self.bpu_skips,
            warmup=not self.warmup_complete,
        )
        return self.results

    def _schedule_due_queries(self, now: float) -> None:
        """Schedule a query batch when its deadline has arrived."""
        if not self.query_exhausted and now >= self.next_query_due:
            self.stats_query_drifts.append(now - self.next_query_due)
            if len(self.in_flight) > self.skip_on_backpressure:
                self.bpq_skips += 1
                if self.verbose in {"query", "all"}:
                    print(
                        f"WARNING: skipping query tick due to backpressure "
                        f"(outstanding={len(self.in_flight)}, "
                        f"threshold={self.skip_on_backpressure})",
                        file=sys.stderr,
                    )
                self.next_query_due += self.query_tick_seconds
                return
            self._schedule_queries()
            self.next_query_due += self.query_tick_seconds

    def _schedule_due_updates(self, now: float, query_pending: bool) -> None:
        """Schedule an update batch when its deadline and query work remain."""
        if (
            self.update_tick_seconds is not None
            and query_pending
            and now >= self.next_update_due
        ):
            self.stats_update_drifts.append(now - self.next_update_due)
            if len(self.in_flight) > self.skip_on_backpressure:
                self.bpu_skips += 1
                if self.verbose in {"updates", "all"}:
                    print(
                        f"WARNING: skipping update tick due to backpressure "
                        f"(outstanding={len(self.in_flight)}, "
                        f"threshold={self.skip_on_backpressure})",
                        file=sys.stderr,
                    )
                self.next_update_due += self.update_tick_seconds
                return
            self._schedule_updates()
            self.next_update_due += self.update_tick_seconds

    def _schedule_queries(self) -> None:
        """Schedule one query batch and update query exhaustion state."""
        end = min(self.query_index + self.query_count, len(self.query_ids))
        for query_index in range(self.query_index, end):
            query_id = self.query_ids[query_index]
            query_vector = self.query_vectors[query_index]
            task = asyncio.create_task(
                _query(
                    self.vectors_client,
                    query_id,
                    query_vector,
                    self.ground_truth.get(str(query_id), [])[: self.top_k],
                    self.top_k,
                )
            )
            self.in_flight[task] = (
                "query",
                self.query_number >= self.warmup_queries,
                self.query_number + 1,
            )
            if self.query_number < self.warmup_queries:
                self.warmup_pending.add(task)
            self.query_number += 1
        self.query_index = end
        self.query_exhausted = self.query_index >= len(self.query_ids)

    def _schedule_updates(self) -> None:
        """Schedule one update batch."""
        assert self.doc_ids is not None
        doc_ids, vectors = _make_updates(
            self.doc_ids,
            self.vectors_by_doc_id,
            self.update_procedure,
            self.rng,
            self.update_count,
        )
        task = asyncio.create_task(
            _update(self.vectors_client, doc_ids, vectors)
        )
        self.in_flight[task] = (
            "update",
            self.query_number >= self.warmup_queries,
            self.update_number + 1,
        )
        self.update_number += 1

    def _query_pending(self) -> bool:
        """Return whether queries remain to be scheduled or completed."""
        return not self.query_exhausted or any(
            kind == "query" for kind, _, _ in self.in_flight.values()
        )

    def _sleep_duration(self, now: float) -> float:
        """Return the time until the next scheduler or summary deadline."""
        deadlines = [self.next_query_due]
        if self.verbose is None:
            deadlines.append(self.next_summary_due)
        return max(0, min(deadlines) - now)

    def _completion_timeout(self, now: float, query_pending: bool) -> float | None:
        """Return the timeout until the next due operation or summary."""
        deadlines = [] if self.query_exhausted else [self.next_query_due]
        if self.update_tick_seconds is not None and query_pending:
            deadlines.append(self.next_update_due)
        if self.verbose is None:
            deadlines.append(self.next_summary_due)
        return max(0, min(deadlines) - now) if deadlines else None

    def _process_completed(self, done) -> None:
        """Process completed query and update tasks on the loop thread."""
        for task in done:
            kind, measured, operation_number = self.in_flight.pop(task)
            if kind == "query":
                query_id, latency, recall = task.result()
                if not measured:
                    self.warmup_pending.discard(task)
                self.stats_results.append((query_id, latency, recall))
                if measured:
                    self.results.append((query_id, latency, recall))
                if self.verbose in {"query", "all"}:
                    _log_result(
                        query_id,
                        latency,
                        recall,
                        self.stats_results,
                        self.benchmark_started,
                        self.in_flight,
                        measured=True,
                        query_number=operation_number,
                    )
                continue

            doc_ids, vectors, latency = task.result()
            final_updates = dict(zip(doc_ids, vectors))
            updated_doc_ids = list(final_updates)
            updated_vectors = np.asarray(
                [final_updates[doc_id] for doc_id in updated_doc_ids],
                dtype=np.float32,
            )
            for doc_id, vector in zip(updated_doc_ids, updated_vectors):
                self.vectors_by_doc_id[doc_id] = vector
            if self.update_procedure != "none":
                _update_ground_truth(
                    self.ground_truth_queries,
                    self.ground_truth_query_ids,
                    self.ground_truth,
                    self.ground_truth_thresholds,
                    self.ground_truth_scores,
                    updated_doc_ids,
                    updated_vectors,
                    self.top_k,
                )
            self.update_documents_completed += len(doc_ids)
            self.stats_update_latencies.append(latency)
            self.stats_update_documents += len(doc_ids)
            if measured:
                self.update_latencies.append(latency)
            if self.verbose in {"updates", "all"}:
                _log_update(
                    self.update_documents_completed,
                    latency,
                    self.stats_update_latencies,
                    self.benchmark_started,
                    self.in_flight,
                    True,
                )
        self._maybe_finish_warmup()

    def _maybe_finish_warmup(self) -> None:
        """Reset rolling statistics after every warmup query completes."""
        if (
            not self.warmup_complete
            and self.query_number >= self.warmup_queries
            and not self.warmup_pending
        ):
            self.warmup_complete = True
            self.stats_results.clear()
            self.stats_update_latencies.clear()
            self.stats_update_documents = 0
            self.stats_query_drifts.clear()
            self.stats_update_drifts.clear()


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
    average_latency = sum(result[1] for result in results) / len(results)
    average_recall = sum(result[2] for result in results) / len(results)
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
    update_documents: int,
    query_drifts: list[float],
    update_drifts: list[float],
    benchmark_started: float,
    in_flight,
    bpq_skips: int = 0,
    bpu_skips: int = 0,
    warmup: bool = False,
) -> None:
    """Print rolling query and update statistics when detail logs are off."""
    elapsed = perf_counter() - benchmark_started
    pending_queries, pending_updates = _pending_counts(in_flight)
    query_latency = (
        f"{sum(result[1] for result in results) / len(results):.6f}s"
        if results
        else "N/A"
    )
    query_recall = (
        f"{sum(result[2] for result in results) / len(results):.4f}"
        if results
        else "N/A"
    )
    update_request_latency = (
        f"{sum(update_latencies) / len(update_latencies):.6f}s"
        if update_latencies
        else "N/A"
    )
    update_document_latency = (
        f"{sum(update_latencies) / update_documents:.6f}s"
        if update_documents
        else "N/A"
    )
    qps = len(results) / elapsed if elapsed else 0.0
    ups = update_documents / elapsed if elapsed else 0.0
    query_drift = (
        f"{sum(query_drifts) / len(query_drifts):.6f}s"
        if query_drifts
        else "N/A"
    )
    update_drift = (
        f"{sum(update_drifts) / len(update_drifts):.6f}s"
        if update_drifts
        else "N/A"
    )
    print(
        f"Summary: queries={len(results)} avg_query_latency={query_latency} "
        f"avg_query_recall={query_recall} qps={qps:.2f}, "
        f"updates={update_documents} "
        f"avg_update_req_latency={update_request_latency} "
        f"avg_update_doc_latency={update_document_latency} ups={ups:.2f}, "
        f"pq={pending_queries} pu={pending_updates} "
        f"upd_drift={update_drift} sch_drift={query_drift} "
        f"bpq_skips={bpq_skips} bpu_skips={bpu_skips}"
        + (" (warmup)" if warmup else ""),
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
    update_documents: int,
    latency: float,
    latencies: list[float],
    benchmark_started: float,
    in_flight,
    measured: bool,
) -> None:
    """Log one update using the same operation format as queries."""
    _log_operation(
        "Update",
        update_documents,
        latency,
        latencies,
        benchmark_started,
        in_flight,
        average_latency=sum(latencies) / len(latencies),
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
    vectors_client: VectorsClient,
    query_id: str,
    query_vector: np.ndarray,
    expected_doc_ids: Sequence[str],
    top_k: int,
) -> tuple[str, float, float]:
    """Run one query and calculate its latency and recall."""
    retrieved_doc_ids, latency = await vectors_client.query(
        query_id, query_vector, top_k=top_k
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


def _make_updates(
    doc_ids: Sequence[str],
    vectors_by_doc_id: dict[str, np.ndarray],
    procedure: str | None,
    rng: np.random.Generator,
    update_count: int,
) -> tuple[list[str], list[np.ndarray]]:
    """Create one batch of vector updates."""
    updates = [
        _make_update(doc_ids, vectors_by_doc_id, procedure, rng)
        for _ in range(update_count)
    ]
    return [doc_id for doc_id, _ in updates], [vector for _, vector in updates]


async def _update(
    vectors_client: VectorsClient, doc_ids: list[str], vectors: list[np.ndarray]
) -> tuple[list[str], list[np.ndarray], float]:
    """Send one batch of vector updates after a successful response."""
    latency = await vectors_client.update(doc_ids, vectors)
    return doc_ids, vectors, latency


def _ground_truth_thresholds(
    query_ids: np.ndarray,
    queries: np.ndarray,
    ground_truth: dict[str, list[str]],
    vectors_by_doc_id: dict[str, np.ndarray],
    top_k: int,
) -> np.ndarray:
    """Calculate each query's current top-k inclusion threshold."""
    thresholds = np.full(len(query_ids), -np.inf, dtype=np.float32)
    for query_index, (query_id, query_vector) in enumerate(zip(query_ids, queries)):
        query_id = str(query_id)
        ranked_ids = ground_truth.get(query_id, [])[:top_k]
        thresholds[query_index] = (
            min(
                float(np.dot(query_vector, vectors_by_doc_id[doc_id]))
                for doc_id in ranked_ids
            )
            if len(ranked_ids) == top_k
            else -np.inf
        )
    return thresholds


def _ground_truth_scores(
    query_ids: np.ndarray,
    queries: np.ndarray,
    ground_truth: dict[str, list[str]],
    vectors_by_doc_id: dict[str, np.ndarray],
    top_k: int,
) -> np.ndarray:
    """Calculate the current scores for each query's ranked documents."""
    scores = np.full((len(query_ids), top_k), -np.inf, dtype=np.float32)
    for query_index, (query_id, query_vector) in enumerate(zip(query_ids, queries)):
        for rank, doc_id in enumerate(ground_truth.get(str(query_id), [])[:top_k]):
            scores[query_index, rank] = np.dot(
                query_vector, vectors_by_doc_id[doc_id]
            )
    return scores


def _update_ground_truth(
    queries: np.ndarray,
    query_ids: np.ndarray,
    ground_truth: dict[str, list[str]],
    thresholds: np.ndarray,
    ground_truth_scores: np.ndarray,
    updated_doc_ids: list[str],
    updated_vectors: np.ndarray,
    top_k: int,
) -> None:
    """Apply a successful update batch to the in-memory rankings."""
    dot_products = queries @ updated_vectors.T
    changed = dot_products > thresholds[:, np.newaxis]
    ranked_matrix = np.asarray(
        [ground_truth.get(str(query_id), [])[:top_k] for query_id in query_ids],
        dtype=object,
    )
    already_ranked = (
        ranked_matrix[:, :, np.newaxis]
        == np.asarray(updated_doc_ids, dtype=object)[np.newaxis, np.newaxis, :]
    ).any(axis=1)
    changed |= already_ranked
    for query_index, update_index in zip(*np.nonzero(changed)):
        query_id = str(query_ids[query_index])
        updated_doc_id = updated_doc_ids[int(update_index)]
        ranked_ids = ground_truth.get(query_id, [])[:top_k]
        if not ranked_ids:
            continue
        candidate_score = float(dot_products[query_index, update_index])
        candidate_ids = list(ranked_ids)
        candidate_scores = ground_truth_scores[query_index].copy()
        if updated_doc_id in candidate_ids:
            candidate_scores[candidate_ids.index(updated_doc_id)] = candidate_score
        else:
            candidate_ids.append(updated_doc_id)
            candidate_scores = np.append(candidate_scores, candidate_score)
        order = np.argsort(-candidate_scores, kind="stable")[:top_k]
        ranked_ids = [candidate_ids[int(index)] for index in order]
        ranked_scores = candidate_scores[order]
        ground_truth[query_id] = ranked_ids
        ground_truth_scores[query_index] = -np.inf
        ground_truth_scores[query_index, : len(ranked_scores)] = ranked_scores
        thresholds[query_index] = (
            float(ranked_scores[-1]) if len(ranked_scores) == top_k else -np.inf
        )


def _recall(retrieved_doc_ids: Sequence[str], expected_doc_ids: Sequence[str]) -> float:
    """Calculate top-k recall as overlap divided by true top-k count."""
    if not expected_doc_ids:
        return 0.0
    return len(set(retrieved_doc_ids) & set(expected_doc_ids)) / len(expected_doc_ids)
