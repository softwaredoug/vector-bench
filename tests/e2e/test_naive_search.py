import os
import signal
import struct
import subprocess
import sys
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import h5py
import pytest

import numpy as np


def _binary_update_body(doc_ids, vectors):
    vectors = np.asarray(vectors, dtype="<f4")
    body = bytearray(struct.pack("<4sII", b"VBU1", len(doc_ids), vectors.shape[1]))
    for doc_id in doc_ids:
        encoded = doc_id.encode()
        body.extend(struct.pack("<I", len(encoded)))
        body.extend(encoded)
    body.extend(vectors.tobytes())
    return bytes(body)


@pytest.fixture
def index_path(tmp_path):
    index_path = tmp_path / "embeddings.h5"
    vectors = np.array(
        [
            [1, 0, *([0] * 15), 1000, 0, 0],
            [1, 1, *([0] * 15), 0, 0, 0],
            [0, 0, *([0] * 15), 2000, 0, 0],
        ],
        dtype=np.float32,
    )
    with h5py.File(index_path, "w") as index_file:
        index_file.create_dataset(
            "doc_ids", data=[doc_id.encode() for doc_id in ["doc-a", "doc-b", "doc-c"]]
        )
        index_file.create_dataset("vectors", data=vectors)
    return index_path


def test_naive_search_indexes_and_queries_embeddings(index_path):
    port = 18765
    print("Launching process")
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "from exps import serve; from exps.naive import VectorIndex; serve.serve(VectorIndex)",
            "--index",
            str(index_path),
            "--port",
            str(port),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    print("Process launched")

    try:
        # assert_no_stderr(process)
        assert process.stdout is not None
        assert any(
            line.strip() == "READY"
            for line in iter(process.stdout.readline, "")
        )

        request = Request(
            f"http://127.0.0.1:{port}/query",
            data=urlencode(
                {
                    "query_id": "q1",
                    "vector": ",".join(["1", "1"] + ["0"] * 18),
                    "top_k": "2",
                }
            ).encode(),
            method="POST",
        )
        with urlopen(request) as response:
            result = response.read().decode().splitlines()

        assert result == [
            "1,q1,doc-b",
            "2,q1,doc-a",
        ]
    finally:
        process.terminate()
        process.wait(timeout=5)


def test_pylucene_indexes_and_queries_embeddings(index_path):
    pytest.importorskip("lucene")
    port = 18769
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "from exps.pylucene import main; main()",
            "--index",
            str(index_path),
            "--port",
            str(port),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    try:
        assert process.stdout is not None
        assert any(
            line.strip() == "READY"
            for line in iter(process.stdout.readline, "")
        )
        request = Request(
            f"http://127.0.0.1:{port}/query",
            data=urlencode(
                {
                    "query_id": "q1",
                    "vector": ",".join(["1", "1"] + ["0"] * 18),
                    "top_k": "2",
                }
            ).encode(),
            method="POST",
        )
        with urlopen(request) as response:
            result = response.read().decode().splitlines()

        assert result[0] == "1,q1,doc-b"
    finally:
        process.terminate()
        process.wait(timeout=5)


def test_pylucene_updates_vectors(index_path):
    pytest.importorskip("lucene")
    port = 18770
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "from exps.pylucene import main; main()",
            "--index",
            str(index_path),
            "--port",
            str(port),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    try:
        assert process.stdout is not None
        assert any(
            line.strip() == "READY"
            for line in iter(process.stdout.readline, "")
        )
        request = Request(
            f"http://127.0.0.1:{port}/update",
            data=_binary_update_body(["doc-c"], [[10, 0] + [0] * 18]),
            headers={"Content-Type": "application/octet-stream"},
            method="POST",
        )
        with urlopen(request) as response:
            assert response.status == 200

        request = Request(
            f"http://127.0.0.1:{port}/query",
            data=urlencode(
                {
                    "query_id": "q1",
                    "vector": ",".join(["1", "0"] + ["0"] * 18),
                    "top_k": "1",
                }
            ).encode(),
            method="POST",
        )
        with urlopen(request) as response:
            assert response.read().decode().strip() == "1,q1,doc-c"
    finally:
        process.terminate()
        process.wait(timeout=5)


def test_naive_search_index_size_truncates_http_index(index_path):
    port = 18766
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "from exps.naive import main; main()",
            "--index",
            str(index_path),
            "--port",
            str(port),
            "--index-size",
            "2",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    try:
        assert process.stdout is not None
        assert any(
            line.strip() == "READY"
            for line in iter(process.stdout.readline, "")
        )

        request = Request(
            f"http://127.0.0.1:{port}/query",
            data=urlencode(
                {
                    "query_id": "q1",
                    "vector": ",".join(["0"] * 19 + ["1"]),
                    "top_k": "50",
                }
            ).encode(),
            method="POST",
        )
        with urlopen(request) as response:
            result = response.read().decode().splitlines()

        assert result
        assert all("doc-c" not in line for line in result)
    finally:
        process.terminate()
        process.wait(timeout=5)


def test_naive_search_test_mode_queries_corpus_until_interrupted(index_path):
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "from exps.naive import main; main()",
            "--index",
            str(index_path),
            "--test",
            "--index-size",
            "2",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    try:
        assert process.stdout is not None
        output = []
        while not any("TEST MODE" in line for line in output):
            line = process.stdout.readline()
            assert line, process.stderr.read() if process.stderr else ""
            output.append(line)
        while not (
            any("query_doc_id=doc-" in line for line in output)
            and any("update_count=20" in line for line in output)
        ):
            line = process.stdout.readline()
            assert line, process.stderr.read() if process.stderr else ""
            output.append(line)
        os.kill(process.pid, signal.SIGINT)
        output.extend(process.communicate(timeout=5)[0].splitlines(keepends=True))

        assert process.returncode == 0
        assert any("doc-a" in line or "doc-b" in line for line in output)
        assert any("update_count=20" in line for line in output)
        assert not any("doc-c" in line for line in output)
        assert any("query_doc_id=doc-" in line for line in output)
        assert any(
            "results=[(" in line and line.count(",") >= 6 for line in output
        )
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=5)


def test_pylucene_test_mode_stops_on_interrupt(index_path):
    pytest.importorskip("lucene")
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "from exps.pylucene import main; main()",
            "--index",
            str(index_path),
            "--test",
            "--index-size",
            "2",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    try:
        assert process.stdout is not None
        while True:
            line = process.stdout.readline()
            assert line, process.stderr.read() if process.stderr else ""
            if "query_doc_id=doc-" in line:
                break
        process.send_signal(signal.SIGINT)
        process.communicate(timeout=5)
        assert process.returncode == 0
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=5)


def test_naive_search_updates_vectors(index_path):
    port = 18767
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "from exps.naive import main; main()",
            "--index",
            str(index_path),
            "--port",
            str(port),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    try:
        assert process.stdout is not None
        assert any(
            line.strip() == "READY"
            for line in iter(process.stdout.readline, "")
        )
        request = Request(
            f"http://127.0.0.1:{port}/update",
            data=_binary_update_body(
                ["doc-c", "doc-b"],
                [[10, 0] + [0] * 18, [0, 10] + [0] * 18],
            ),
            headers={"Content-Type": "application/octet-stream"},
            method="POST",
        )
        with urlopen(request) as response:
            assert response.status == 200
            assert struct.unpack("<Q", response.read())[0] == 1

        request = Request(
            f"http://127.0.0.1:{port}/update",
            data=_binary_update_body(
                ["doc-c"],
                [[9, 0] + [0] * 18],
            ),
            headers={"Content-Type": "application/octet-stream"},
            method="POST",
        )
        with urlopen(request) as response:
            assert struct.unpack("<Q", response.read())[0] == 2

        request = Request(
            f"http://127.0.0.1:{port}/query",
            data=urlencode(
                {
                    "query_id": "q1",
                    "vector": ",".join(["1", "0"] + ["0"] * 18),
                    "top_k": "1",
                }
            ).encode(),
            method="POST",
        )
        with urlopen(request) as response:
            assert response.read().decode().strip() == "1,q1,doc-c"
    finally:
        process.terminate()
        process.wait(timeout=5)


def test_student_index_can_opt_into_updates(index_path, tmp_path):
    port = 18768
    marker = tmp_path / "update.txt"
    student = """
import os
from exps.serve import serve

class UpdatingIndex:
    @staticmethod
    def index(doc_ids, vectors):
        return UpdatingIndex()

    def query(self, query_vector, top_k=50):
        return []

    def update(self, doc_ids, vectors):
        with open(os.environ["UPDATE_MARKER"], "w") as output:
            output.write(";".join(
                doc_id + ":" + ",".join(str(value) for value in vector)
                for doc_id, vector in zip(doc_ids, vectors)
            ))

serve(UpdatingIndex)
"""
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            student,
            "--index",
            str(index_path),
            "--port",
            str(port),
        ],
        env={**os.environ, "UPDATE_MARKER": str(marker)},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    try:
        assert process.stdout is not None
        assert any(
            line.strip() == "READY"
            for line in iter(process.stdout.readline, "")
        )
        request = Request(
            f"http://127.0.0.1:{port}/update",
            data=_binary_update_body(["doc-a", "doc-b"], [[1, 0], [0, 1]]),
            headers={"Content-Type": "application/octet-stream"},
            method="POST",
        )
        with urlopen(request) as response:
            assert response.status == 200
        assert marker.read_text().startswith("doc-a:1.0,0.0;doc-b:0.0,1.0")
    finally:
        process.terminate()
        process.wait(timeout=5)
