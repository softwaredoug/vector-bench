from io import StringIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest

from vector_bench.search import _log_summary, _make_update, _update_ground_truth, search


@patch(
    "vector_bench.search._post_query",
    new_callable=AsyncMock,
    return_value=(["doc-a", "doc-b"], 0.01),
)
def test_search_prints_query_and_average_metrics(mock_post_query):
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

    rows = output.getvalue().splitlines()
    assert rows[0].split(",")[0] == "q1"
    assert float(rows[0].split(",")[2]) == 0.5
    assert rows[1].startswith(",")
    assert float(rows[1].split(",")[2]) == 0.5
    mock_post_query.assert_called_once()
    call_args = mock_post_query.call_args.args
    assert call_args[:2] == (1234, "q1")
    np.testing.assert_array_equal(call_args[2], np.array([1, 2]))
    assert mock_post_query.call_args.kwargs["top_k"] == 2


@patch(
    "vector_bench.search._post_query",
    new_callable=AsyncMock,
    return_value=(["doc-a"], 0.01),
)
def test_search_logs_metrics_for_async_query_batches(mock_post_query, capsys):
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
    assert mock_post_query.call_count == 2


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
    assert call_args[1] == ["q1", "q1", "q1"]
    np.testing.assert_array_equal(call_args[2], np.array([[1, 2], [1, 2], [1, 2]]))
    assert call_args[-2] == 2
    assert call_args[-1] == "query"


@patch(
    "vector_bench.search._post_query",
    new_callable=AsyncMock,
    return_value=(["doc-a"], 0.01),
)
def test_search_logs_warmup_queries_without_aggregating_them(mock_post_query, capsys):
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


def test_update_ground_truth_skips_vectors_below_cached_threshold():
    query_vectors = {"q1": np.array([1, 0], dtype=np.float32)}
    ground_truth = {"q1": ["doc-a"]}
    vectors = {
        "doc-a": np.array([1, 0], dtype=np.float32),
        "doc-b": np.array([0, 1], dtype=np.float32),
    }
    thresholds = {"q1": 1.0}

    _update_ground_truth(
        query_vectors,
        ground_truth,
        vectors,
        thresholds,
        "doc-b",
        top_k=1,
    )

    assert ground_truth == {"q1": ["doc-a"]}
    assert thresholds == {"q1": 1.0}


def test_none_update_procedure_preserves_the_selected_vector():
    vector = np.array([1, 2], dtype=np.float32)
    doc_id, updated = _make_update(
        ["doc-a"],
        {"doc-a": vector},
        "none",
        np.random.default_rng(1),
    )

    assert doc_id == "doc-a"
    np.testing.assert_array_equal(updated, vector)


def test_summary_marks_warmup_statistics(capsys):
    _log_summary(
        [("q1", 0.1, 1.0)],
        [0.05],
        10,
        0.0,
        None,
        warmup=True,
    )

    assert capsys.readouterr().err.rstrip().endswith("(warmup)")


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
