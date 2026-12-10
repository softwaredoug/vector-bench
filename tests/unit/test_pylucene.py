from unittest.mock import Mock, patch

import numpy as np
import pytest

lucene = pytest.importorskip("lucene")

from exps.pylucene import VectorIndex  # noqa: E402


def _index(docs_since_commit: int = 0, last_commit_time: float = 100.0):
    index = object.__new__(VectorIndex)
    index.writer = Mock()
    index.reader = Mock()
    index.searcher = Mock()
    index.stored_fields = Mock()
    index.lock = Mock()
    index.lock.__enter__ = Mock(return_value=index.lock)
    index.lock.__exit__ = Mock(return_value=None)
    index.docs_since_commit = docs_since_commit
    index.last_commit_time = last_commit_time
    return index


@patch("exps.pylucene.DirectoryReader.openIfChanged", return_value=None)
@patch("exps.pylucene.time.monotonic", return_value=100.0)
@patch("exps.pylucene.lucene.getVMEnv")
def test_pylucene_commits_when_document_threshold_is_reached(
    mock_vm, mock_monotonic, mock_open_if_changed
):
    index = _index(docs_since_commit=49_999)

    with patch.object(VectorIndex, "_document", return_value=Mock()):
        index.update(["doc-1"], [np.zeros(2, dtype=np.float32)])

    index.writer.commit.assert_called_once_with()
    assert index.docs_since_commit == 0


@patch("exps.pylucene.DirectoryReader.openIfChanged", return_value=None)
@patch("exps.pylucene.time.monotonic", return_value=400.0)
@patch("exps.pylucene.lucene.getVMEnv")
def test_pylucene_commits_when_time_threshold_is_reached(
    mock_vm, mock_monotonic, mock_open_if_changed
):
    index = _index(last_commit_time=100.0)

    with patch.object(VectorIndex, "_document", return_value=Mock()):
        index.update(["doc-1"], [np.zeros(2, dtype=np.float32)])

    index.writer.commit.assert_called_once_with()
    assert index.docs_since_commit == 0
