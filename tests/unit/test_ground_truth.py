import numpy as np

from vector_bench.search.ground_truth import GroundTruth


def _ground_truth() -> GroundTruth:
    queries = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    doc_ids = ["doc1", "doc2", "doc3", "doc4"]
    vectors = np.array(
        [[1.0, 0.0], [0.8, 0.0], [0.0, 1.0], [0.0, 0.8]],
        dtype=np.float32,
    )
    return GroundTruth(
        queries,
        ["query1", "query2"],
        doc_ids,
        vectors,
        {"query1": ["doc1", "doc2"], "query2": ["doc3", "doc4"]},
        top_k=2,
    )


def test_ground_truth_stores_rankings_as_corpus_indices():
    ground_truth = _ground_truth()

    np.testing.assert_array_equal(
        ground_truth.ranking_indices,
        np.array([[0, 1], [2, 3]], dtype=np.intp),
    )
    assert ground_truth.ranked_doc_ids("query1") == ["doc1", "doc2"]


def test_ground_truth_recomputes_all_rankings_after_updates():
    ground_truth = _ground_truth()

    ground_truth.apply_updates(
        ["doc3", "doc4"],
        np.array([[0.95, 0.1], [0.0, 0.9]], dtype=np.float32),
    )

    assert ground_truth.ranked_doc_ids("query1") == ["doc1", "doc3"]
    assert ground_truth.ranked_doc_ids("query2") == ["doc4", "doc3"]


def test_ground_truth_generates_update_vectors_from_corpus():
    ground_truth = _ground_truth()

    doc_ids, vectors = ground_truth.update(
        "none",
        np.random.default_rng(1),
        update_count=3,
    )

    assert len(doc_ids) == 3
    assert vectors.shape == (3, 2)
    for doc_id, vector in zip(doc_ids, vectors):
        corpus_index = ground_truth.doc_ids.tolist().index(doc_id)
        np.testing.assert_array_equal(vector, ground_truth.vectors[corpus_index])


def test_ground_truth_recall_calculates_top_k_overlap():
    ground_truth = _ground_truth()

    assert ground_truth.recall("query1", ["doc1"]) == 0.5
    assert ground_truth.recall("query1", ["unknown"]) == 0.0


def test_ground_truth_updates_match_full_corpus_oracle():
    rng = np.random.default_rng(42)
    query_count = 7
    corpus_size = 31
    dimensions = 5
    top_k = 6
    queries = rng.normal(size=(query_count, dimensions)).astype(np.float32)
    corpus_vectors = rng.normal(size=(corpus_size, dimensions)).astype(np.float32)
    corpus_doc_ids = [f"doc-{index}" for index in range(corpus_size)]
    initial_order = np.argsort(
        -(queries @ corpus_vectors.T),
        axis=1,
        kind="stable",
    )[:, :top_k]
    initial_doc_ids = {
        f"query-{query_index}": [
            corpus_doc_ids[doc_index]
            for doc_index in initial_order[query_index]
        ]
        for query_index in range(query_count)
    }
    ground_truth = GroundTruth(
        queries,
        list(initial_doc_ids),
        corpus_doc_ids,
        corpus_vectors,
        initial_doc_ids,
        top_k,
    )

    for _ in range(5):
        update_indices = rng.integers(corpus_size, size=8)
        update_doc_ids = [corpus_doc_ids[index] for index in update_indices]
        update_vectors = rng.normal(size=(8, dimensions)).astype(np.float32)
        ground_truth.apply_updates(update_doc_ids, update_vectors)

        expected_order = np.argsort(
            -(queries @ ground_truth.vectors.T),
            axis=1,
            kind="stable",
        )[:, :top_k]
        np.testing.assert_array_equal(ground_truth.ranking_indices, expected_order)
