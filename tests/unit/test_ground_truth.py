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
        version=1,
    )

    assert ground_truth.version == 1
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
    assert ground_truth.doc_ids is not None
    assert ground_truth.vectors is not None
    for doc_id, vector in zip(doc_ids, vectors):
        corpus_index = ground_truth.doc_ids.tolist().index(doc_id)
        np.testing.assert_array_equal(vector, ground_truth.vectors[corpus_index])


def test_ground_truth_recall_calculates_top_k_overlap():
    ground_truth = _ground_truth()

    assert ground_truth.recall("query1", ["doc1"]) == 0.5
    assert ground_truth.recall("query1", ["unknown"]) == 0.0
    assert ground_truth.recall("query1", ["doc1"], version=1) is None


def test_ground_truth_updates_match_threshold_candidate_oracle():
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
    assert ground_truth.ranking_indices is not None

    for version in range(1, 6):
        update_indices = rng.integers(corpus_size, size=8)
        update_doc_ids = [corpus_doc_ids[index] for index in update_indices]
        update_vectors = rng.normal(size=(8, dimensions)).astype(np.float32)
        final_updates = {
            doc_id: vector
            for doc_id, vector in zip(update_doc_ids, update_vectors)
        }
        final_doc_ids = list(final_updates)
        final_vectors = np.asarray(
            [final_updates[doc_id] for doc_id in final_doc_ids],
            dtype=np.float32,
        )
        final_indices = np.asarray(
            [corpus_doc_ids.index(doc_id) for doc_id in final_doc_ids],
            dtype=np.intp,
        )
        old_rankings = ground_truth.ranking_indices.copy()
        old_thresholds = ground_truth._ranking_thresholds.copy()
        expected_rankings = []
        for query_index in range(query_count):
            candidate_indices = np.concatenate(
                (
                    old_rankings[query_index],
                    final_indices[
                        (queries[query_index] @ final_vectors.T)
                        > old_thresholds[query_index]
                    ],
                )
            )
            _, first_indices = np.unique(candidate_indices, return_index=True)
            candidate_indices = candidate_indices[np.sort(first_indices)]
            updated_corpus = corpus_vectors.copy()
            updated_corpus[final_indices] = final_vectors
            scores = queries[query_index] @ updated_corpus[candidate_indices].T
            expected_rankings.append(
                candidate_indices[np.argsort(-scores, kind="stable")[:top_k]]
            )
        ground_truth.apply_updates(update_doc_ids, update_vectors, version=version)

        np.testing.assert_array_equal(
            ground_truth.ranking_indices,
            np.asarray(expected_rankings),
        )
        corpus_vectors[final_indices] = final_vectors
