import re
import sys

import numpy as np
import pytest

from vector_bench.main import main
from vector_bench.storage import write_index, write_queries


@pytest.mark.parametrize(("variant", "settings"), [
    ("productquant", {"PQ_SUBVECTORS": "2", "PQ_CENTROIDS": "4", "PQ_NUM_SAMPLES": "16"}),
    ("pca", {"PCA_DIMENSIONS": "2", "PCA_NUM_SAMPLES": "16"}),
    ("ivf", {"IVF_CLUSTERS": "4", "IVF_NUM_SAMPLES": "16"}),
    ("binaryquant", {"BINARYQUANT_PROJECTIONS": "0"}),
    ("turboquant", {"TURBOQUANT_PROJECTIONS": "13"}),
    ("greedy_graph", {"GREEDY_LINKS_PER_INSERT": "4", "GREEDY_RESTARTS": "1"}),
    ("graph_bfs", {"GRAPH_EF_SEARCH": "1"}),
    ("graph_trimmed", {"GRAPH_EF_SEARCH": "1", "GRAPH_M": "4"}),
    ("hnsw", {"GRAPH_EF_SEARCH": "1", "GRAPH_M": "4"}),
    ("hnsw_filtered", {"GRAPH_EF_SEARCH": "1", "GRAPH_M": "4"}),
])
def test_experiment_settings_reach_the_benchmarked_process(
    variant, settings, tmp_path, monkeypatch, capsys,
):
    for name, value in settings.items():
        monkeypatch.setenv(name, value)
    vectors = np.random.default_rng(416).normal(size=(60, 4)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    ids = [str(row) for row in range(len(vectors))]
    index = tmp_path / "corpus.h5"
    queries = tmp_path / "queries.h5"
    write_index(index, ids, vectors)
    rankings = [ids[row] for row in np.argsort(-(vectors @ vectors[0]))]
    write_queries(queries, ["q"], vectors[:1], {"q": rankings})

    main(["--index", str(index), "--queries", str(queries), "--top-k", "5",
          "--query-tick", "0", "--verbose", "--", sys.executable, "-m", f"exps.{variant}"])
    output = capsys.readouterr()
    assert "Summary: queries=1 " in output.err
    if "GRAPH_EF_SEARCH" in settings:
        query = re.search(r" -- Query:.*? recall=([\d.]+)", output.err)
        assert query is not None
        assert 0 <= float(query[1]) <= 0.2
