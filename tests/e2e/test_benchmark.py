import sys
import time

import pytest

from vector_bench.main import main as benchmark_main
from vector_bench.prepare import main as prepare_main
from vector_bench.runner import launch_student


def test_launch_student_handles_buffered_startup_output(tmp_path):
    with launch_student(
        [
            sys.executable,
            "-c",
            "import time; print('INDEX LOADED'); print('READY', flush=True); time.sleep(10)",
        ],
        tmp_path / "index.h5",
        ready_timeout=1,
    ):
        pass


def test_launch_student_drains_output_after_ready(tmp_path):
    with launch_student(
        [
            sys.executable,
            "-c",
            (
                "import sys, time; "
                "print('READY', flush=True); "
                "sys.stderr.write('x' * 200000); sys.stderr.flush(); "
                "print('DONE', flush=True)"
            ),
        ],
        tmp_path / "index.h5",
        ready_timeout=1,
    ) as student:
        student.process.wait(timeout=1)
        assert student.process.returncode == 0


def test_benchmark_main_replays_prepared_files(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("VECTOR_BENCH_DATA_DIR", str(tmp_path / "cache"))
    index_path = tmp_path / "index.h5"
    queries_path = tmp_path / "queries.h5"

    prepare_main(
        [
            "--dataset",
            "dougs_blog_data",
            "--top-k",
            "5",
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
            "--query-tick",
            "2",
            "--query-count",
            "2",
            "--verbose",
            "--",
            sys.executable,
            "-m",
            "exps.naive",
        ]
    )

    captured = capsys.readouterr()
    output = captured.out.splitlines()
    metrics = output[-11:]
    assert len(metrics) == 11
    assert metrics[-1].startswith(",")
    assert all(len(row.split(",")) == 3 for row in metrics)
    query_logs = [line for line in captured.err.splitlines() if "latency=" in line]
    assert len(query_logs) == 10
    assert all("qps=" in line for line in query_logs)


def test_benchmark_sends_non_blocking_query_batches(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("VECTOR_BENCH_DATA_DIR", str(tmp_path / "cache"))
    index_path = tmp_path / "index.h5"
    queries_path = tmp_path / "queries.h5"
    prepare_main(
        [
            "--dataset",
            "dougs_blog_data",
            "--top-k",
            "1",
            "--index-out",
            str(index_path),
            "--queries-out",
            str(queries_path),
        ]
    )
    capsys.readouterr()

    student = """
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers["Content-Length"])
        self.rfile.read(length)
        time.sleep(0.1)
        body = b"1,q,doc\\n"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass

arguments = __import__("sys").argv
server = ThreadingHTTPServer(
    ("127.0.0.1", int(arguments[arguments.index("--port") + 1])), Handler
)
print("READY", flush=True)
server.serve_forever()
"""
    started = time.perf_counter()
    benchmark_main(
        [
            "--index",
            str(index_path),
            "--queries",
            str(queries_path),
            "--top-k",
            "1",
            "--query-tick",
            "1",
            "--query-count",
            "10",
            "--",
            sys.executable,
            "-c",
            student,
        ]
    )
    elapsed = time.perf_counter() - started
    capsys.readouterr()

    assert elapsed < 0.75


def test_benchmark_requires_scheduled_queries_for_updates(tmp_path):
    with pytest.raises(SystemExit):
        benchmark_main(
            [
                "--index",
                str(tmp_path / "index.h5"),
                "--queries",
                str(tmp_path / "queries.h5"),
                "--update-tick",
                "20",
                "--",
                sys.executable,
                "-m",
                "exps.naive",
            ]
        )


def test_benchmark_runs_scheduled_updates_with_queries(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("VECTOR_BENCH_DATA_DIR", str(tmp_path / "cache"))
    index_path = tmp_path / "index.h5"
    queries_path = tmp_path / "queries.h5"
    prepare_main(
        [
            "--dataset",
            "dougs_blog_data",
            "--top-k",
            "1",
            "--num-queries",
            "2",
            "--index-out",
            str(index_path),
            "--queries-out",
            str(queries_path),
        ]
    )
    capsys.readouterr()

    student = """
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers["Content-Length"])
        self.rfile.read(length)
        self.send_response(200)
        body = b"1,q,doc\\n" if self.path == "/query" else b"updated\\n"
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass

arguments = __import__("sys").argv
server = ThreadingHTTPServer(
    ("127.0.0.1", int(arguments[arguments.index("--port") + 1])), Handler
)
print("READY", flush=True)
server.serve_forever()
"""
    benchmark_main(
        [
            "--index",
            str(index_path),
            "--queries",
            str(queries_path),
            "--top-k",
            "1",
            "--query-tick",
            "20",
            "--query-count",
            "1",
            "--update-tick",
            "20",
            "--update-count",
            "1",
            "--update-procedure",
            "random",
            "--skip-on-backpressure",
            "20",
            "--rounds",
            "2",
            "--warmup-rounds",
            "1",
            "--verbose",
            "all",
            "--",
            sys.executable,
            "-c",
            student,
        ]
    )

    captured = capsys.readouterr()
    assert captured.out.splitlines()[-1].startswith(",")
    assert "pq=" in captured.err
    assert "pu=" in captured.err
    query_logs = [line for line in captured.err.splitlines() if "-- Query:" in line]
    assert len(query_logs) == 4
    assert all("(N/A)" not in line for line in query_logs)


def test_benchmark_repeats_rounds_and_ignores_warmups(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("VECTOR_BENCH_DATA_DIR", str(tmp_path / "cache"))
    index_path = tmp_path / "index.h5"
    queries_path = tmp_path / "queries.h5"
    prepare_main(
        [
            "--dataset",
            "dougs_blog_data",
            "--top-k",
            "1",
            "--num-queries",
            "2",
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
            "1",
            "--query-tick",
            "1",
            "--query-count",
            "2",
            "--rounds",
            "2",
            "--warmup-rounds",
            "1",
            "--",
            sys.executable,
            "-m",
            "exps.naive",
        ]
    )

    output = capsys.readouterr().out.splitlines()[-3:]
    assert len(output) == 3
    assert output[-1].startswith(",")
