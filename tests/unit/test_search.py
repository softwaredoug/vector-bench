import asyncio
from io import StringIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import pytest

from vector_bench.search import (
    SearchBenchmarkLoop,
    _log_summary,
    _query,
    search,
)
from vector_bench.search.ground_truth import GroundTruth


@patch(
    "vector_bench.search.VectorsClient.query",
    new_callable=AsyncMock,
    return_value=(["doc-a", "doc-b"], 0.01),
)
def test_search_reports_metrics_without_csv_output(mock_query, capsys):
    output = StringIO()

    search(
        SimpleNamespace(port=1234),
        ["q1"],
        np.array([[1, 2]], dtype=np.float32),
        {"q1": ["doc-a", "doc-c"]},
        top_k=2,
        output=output,
        verbose="all",
    )

    assert output.getvalue() == ""
    assert "Query:" in capsys.readouterr().err
    mock_query.assert_called_once()
    call_args = mock_query.call_args.args
    assert call_args[0] == "q1"
    np.testing.assert_array_equal(call_args[1], np.array([1, 2]))
    assert mock_query.call_args.kwargs["top_k"] == 2


@patch(
    "vector_bench.search.VectorsClient.query",
    new_callable=AsyncMock,
    return_value=(["doc-a"], 0.01),
)
def test_search_logs_metrics_for_async_query_batches(mock_query, capsys):
    search(
        SimpleNamespace(port=1234),
        ["q1", "q2"],
        np.array([[1, 2], [3, 4]], dtype=np.float32),
        {"q1": ["doc-a"], "q2": ["doc-a"]},
        top_k=1,
        query_tick=1,
        query_count=2,
        verbose="query",
    )

    logs = [line for line in capsys.readouterr().err.splitlines() if "Query:" in line]
    assert len(logs) == 2
    assert all("latency=" in line for line in logs)
    assert all("qps=" in line for line in logs)
    assert all("recall=" in line for line in logs)
    assert all("pq=0" in line for line in logs)
    assert all("pu=0" in line for line in logs)
    assert mock_query.call_count == 2


@patch(
    "vector_bench.search.SearchBenchmarkLoop",
)
def test_search_streams_rounds_and_marks_warmup_queries(mock_loop):
    mock_loop.return_value.run = AsyncMock(return_value=[("q1", 0.1, 1.0)])
    search(
        SimpleNamespace(port=1234),
        ["q1"],
        np.array([[1, 2]], dtype=np.float32),
        {"q1": ["doc-a"]},
        top_k=1,
        rounds=3,
        warmup_rounds=2,
        verbose="query",
    )

    call_args = mock_loop.call_args.args
    assert call_args[1].query_ids.tolist() == ["q1", "q1", "q1"]
    np.testing.assert_array_equal(
        call_args[1].queries,
        np.array([[1, 2], [1, 2], [1, 2]]),
    )
    assert call_args[-2] == 2
    assert call_args[-1] == "query"


@patch(
    "vector_bench.search.VectorsClient.query",
    new_callable=AsyncMock,
    return_value=(["doc-a"], 0.01),
)
def test_search_logs_warmup_queries_without_aggregating_them(mock_query, capsys):
    search(
        SimpleNamespace(port=1234),
        ["q1"],
        np.array([[1, 2]], dtype=np.float32),
        {"q1": ["doc-a"]},
        top_k=1,
        rounds=2,
        warmup_rounds=1,
        verbose="query",
    )

    logs = [line for line in capsys.readouterr().err.splitlines() if "Query:" in line]
    assert len(logs) == 2
    assert "latency=0.010000s (0.010000s)" in logs[0]
    assert "recall=1.0000 (1.0000)" in logs[0]
    assert "(N/A)" not in logs[1]


def test_search_loop_uses_ground_truth_for_updates():
    loop = SearchBenchmarkLoop(
        1234,
        GroundTruth(
            np.array([[1, 0]], dtype=np.float32),
            ["q1"],
            ["doc-a"],
            np.array([[1, 0]], dtype=np.float32),
            {"q1": ["doc-a"]},
            top_k=1,
        ),
        top_k=1,
        query_tick=200,
        query_count=1,
        update_tick=100,
        update_count=1,
        update_procedure="random",
        skip_on_backpressure=20,
        warmup_queries=0,
        verbose=None,
    )

    assert isinstance(loop.ground_truth, GroundTruth)


def test_query_uses_ground_truth_to_calculate_recall():
    vectors_client = AsyncMock()
    vectors_client.query.return_value = (["doc-a"], 0.01)
    query_vector = np.array([1, 0], dtype=np.float32)
    ground_truth = GroundTruth(
        np.array([query_vector]),
        ["q1"],
        ["doc-a", "doc-b"],
        np.array([[1, 0], [0, 1]], dtype=np.float32),
        {"q1": ["doc-a", "doc-b"]},
        top_k=2,
    )

    result = asyncio.run(_query(vectors_client, ground_truth, "q1", query_vector, 2))

    assert result == ("q1", 0.01, 0.5)


def test_none_update_procedure_preserves_the_selected_vector():
    vector = np.array([[1, 2]], dtype=np.float32)
    ground_truth = GroundTruth(
        np.array([[1, 0]], dtype=np.float32),
        ["q1"],
        ["doc-a", "doc-b"],
        np.vstack((vector, np.array([[3, 4]], dtype=np.float32))),
        {"q1": ["doc-a"]},
        top_k=1,
    )
    doc_ids, updated, original = ground_truth.update(
        "none",
        np.random.default_rng(1),
        update_count=1,
    )

    assert doc_ids == ["doc-b"]
    np.testing.assert_array_equal(updated, np.array([[3, 4]], dtype=np.float32))
    np.testing.assert_array_equal(original, np.array([[3, 4]], dtype=np.float32))


def test_summary_marks_warmup_statistics(capsys):
    _log_summary(
        [("q1", 0.1, 1.0)],
        0.0,
        warmup=True,
    )

    summary = capsys.readouterr().err.rstrip()
    assert "avg_query_latency=0.100000s" in summary
    assert "avg_query_recall=1.0000" in summary
    assert "qps=" in summary
    for field in (
        "updates=",
        "avg_update_req_latency=",
        "avg_update_doc_latency=",
        "ups=",
        "pq=",
        "pu=",
        "upd_drift=",
        "sch_drift=",
        "bpq_skips=",
        "bpu_skips=",
    ):
        assert field not in summary
    assert summary.endswith("(warmup)")


@patch("vector_bench.search.perf_counter", return_value=10.0)
def test_warmup_reset_restarts_rolling_benchmark_timer(mock_perf_counter):
    loop = object.__new__(SearchBenchmarkLoop)
    loop.warmup_complete = False
    loop.query_number = 2
    loop.warmup_queries = 1
    loop.warmup_pending = set()
    loop.benchmark_started = 1.0
    loop.stats_results = [("q1", 0.1, 1.0)]
    loop.stats_update_latencies = [0.1]
    loop.stats_update_documents = 1
    loop.stats_query_drifts = [0.1]
    loop.stats_update_drifts = [0.1]

    loop._maybe_finish_warmup()

    assert loop.benchmark_started == 10.0
    mock_perf_counter.assert_called_once_with()


def test_scheduler_skips_query_and_update_ticks_under_backpressure(capsys):
    loop = object.__new__(SearchBenchmarkLoop)
    loop.query_exhausted = False
    loop.next_query_due = 0.0
    loop.query_tick_seconds = 0.2
    loop.next_update_due = 0.0
    loop.update_tick_seconds = 0.2
    loop.skip_on_backpressure = 1
    loop.verbose = "all"
    loop.bpq_skips = 0
    loop.bpu_skips = 0
    loop.stats_query_drifts = []
    loop.stats_update_drifts = []
    loop.in_flight = {object(): ("query", True, 1), object(): ("update", True, 1)}
    loop._schedule_queries = Mock()
    loop._schedule_updates = Mock()

    loop._schedule_due_queries(1.0)
    loop._schedule_due_updates(1.0, query_pending=True)

    loop._schedule_queries.assert_not_called()
    loop._schedule_updates.assert_not_called()
    assert loop.next_query_due == 0.2
    assert loop.next_update_due == 0.2
    assert loop.bpq_skips == 1
    assert loop.bpu_skips == 1
    assert loop.stats_query_drifts == [1.0]
    assert loop.stats_update_drifts == [1.0]
    warnings = capsys.readouterr().err.splitlines()
    assert "skipping query tick" in warnings[0]
    assert "skipping update tick" in warnings[1]


def test_search_rejects_mismatched_query_ids_and_vectors():
    output = StringIO()

    with pytest.raises(ValueError, match="same length"):
        search(
            SimpleNamespace(port=1234),
            ["q1"],
            np.array([[1], [2]], dtype=np.float32),
            {},
            top_k=1,
            output=output,
        )
