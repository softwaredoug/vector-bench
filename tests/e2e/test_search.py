import sys
import re

from vector_bench.main import main as benchmark_main
from vector_bench.prepare import main as prepare_main


def test_main_searches_student_and_prints_recall_and_latency(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("VECTOR_BENCH_DATA_DIR", str(tmp_path / "cache"))

    index_path = tmp_path / "embeddings.h5"
    queries_path = tmp_path / "queries.h5"
    prepare_main(
        [
            "--dataset",
            "dougs_blog_data",
            "--top-k",
            "10",
            "--index-out",
            str(index_path),
            "--queries-out",
            str(queries_path),
        ]
    )
    capsys.readouterr()
    benchmark_main(
        [
            "--index",
            str(index_path),
            "--queries",
            str(queries_path),
            "--top-k",
            "5",
            "--",
            sys.executable,
            "-m",
            "exps.naive",
        ]
    )

    captured = capsys.readouterr()
    assert "Summary:" in captured.err
    assert "avg_query_latency=" in captured.err
    assert "avg_query_recall=" in captured.err
    summary = next(line for line in captured.err.splitlines() if "Summary:" in line)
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
    match = re.search(r"avg_query_recall=([0-9.]+)", summary)
    assert match is not None
    recall = float(match.group(1))
    assert recall >= 0.99
