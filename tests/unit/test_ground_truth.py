import numpy as np

from vector_bench.search.ground_truth import GroundTruth


def _ground_truth() -> GroundTruth:
    queries = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    doc_ids = ["doc1", "doc2", "doc3", "doc4", "doc5", "doc6"]
    vectors = np.array(
        [
            [1.0, 0.0],
            [0.8, 0.0],
            [0.0, 1.0],
            [0.0, 0.8],
            [0.0, 0.0],
            [0.0, 0.0],
        ],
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


def test_ground_truth_generates_update_vectors_from_corpus():
    ground_truth = _ground_truth()

    doc_ids, new_vectors, original_vectors = ground_truth.update(
        "none",
        np.random.default_rng(1),
        update_count=2,
    )

    assert len(doc_ids) == 2
    assert new_vectors.shape == (2, 2)
    assert original_vectors.shape == (2, 2)
    assert ground_truth.doc_ids is not None
    assert ground_truth.vectors is not None
    assert set(doc_ids).isdisjoint({"doc1", "doc2", "doc3", "doc4"})
    for doc_id, vector in zip(doc_ids, original_vectors):
        corpus_index = ground_truth.doc_ids.tolist().index(doc_id)
        np.testing.assert_array_equal(vector, ground_truth.vectors[corpus_index])


def test_ground_truth_recall_calculates_top_k_overlap():
    ground_truth = _ground_truth()

    assert ground_truth.recall("query1", ["doc1"]) == 0.5
    assert ground_truth.recall("query1", ["unknown"]) == 0.0
