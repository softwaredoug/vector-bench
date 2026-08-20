from vector_bench.search.ground_truth import GroundTruth
from exps.utils.sim import norm, cos_sim
import numpy as np


def test_ground_truth_creates_thresholds():
    # Queries are N queries x d dimension shaped array
    queries = norm(
        [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    )
    query_ids = ["query1", "query2"]

    # Ground truths are N queries x K ground truth vectors x d dimension shaped array
    min_gt_vect = norm([[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]])
    ground_truth_vects = np.array([
        [norm([1.0, 0.0, 0.0]), min_gt_vect[0]],  # Ground truth for query1
        [norm([0.0, 0.0, 1.0]), min_gt_vect[1]],  # Ground truth for query2
    ])
    expected_thresholds = [
        cos_sim(queries[0], min_gt_vect[0]),  # Threshold for query1
        cos_sim(queries[1], min_gt_vect[1]),  # Threshold for query2
    ]
    ground_truth_doc_ids = {
        "query1": ["doc1", "doc2"],
        "query2": ["doc3", "doc4"]
    }
    ground_truth = GroundTruth(queries, query_ids, ground_truth_vects, ground_truth_doc_ids)
    assert np.allclose(ground_truth.thresholds, expected_thresholds)


def test_ground_truth_updates():
    queries = norm(
        [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    )
    query_ids = ["query1", "query2"]

    # Ground truths are N queries x K ground truth vectors x d dimension shaped array
    min_gt_vect = norm([[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]])
    ground_truth_vects = np.array([
        [norm([1.0, 0.0, 0.0]), min_gt_vect[0]],  # Ground truth for query1
        [norm([0.0, 0.0, 1.0]), min_gt_vect[1]],  # Ground truth for query2
    ])
    ground_truth_doc_ids = {
        "query1": ["doc1", "doc2"],
        "query2": ["doc3", "doc4"]
    }

    updates_close_to_best_gt = norm([[0.9, 0.1, 0.1], [0.1, 0.1, 0.9], [0.1, 0.9, 0.1]])
    update_doc_ids = ["doc5", "doc6", "doc7"]
    ground_truth = GroundTruth(queries, query_ids, ground_truth_vects, ground_truth_doc_ids)
    ground_truth.update(updates_close_to_best_gt, update_doc_ids)

    assert ground_truth.ground_truth_doc_ids["query1"].tolist() == ["doc1", "doc5"]
    assert ground_truth.ground_truth_doc_ids["query2"].tolist() == ["doc3", "doc6"]


def test_ground_truth_updates_existing():
    queries = norm(
        [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    )
    query_ids = ["query1", "query2"]

    # Ground truths are N queries x K ground truth vectors x d dimension shaped array
    min_gt_vect = norm([[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]])
    ground_truth_vects = np.array([
        [norm([1.0, 0.0, 0.0]), min_gt_vect[0]],  # Ground truth for query1
        [norm([0.0, 0.0, 1.0]), min_gt_vect[1]],  # Ground truth for query2
    ])
    ground_truth_doc_ids = {
        "query1": ["doc1", "doc2"],
        "query2": ["doc3", "doc4"]
    }

    updates_close_to_best_gt = norm([[0.0, 0.0, 1.0], [0.9, 0.1, 0.1], [0.1, 0.1, 0.9], [0.1, 0.9, 0.1]])
    update_doc_ids = ["doc1", "doc5", "doc6", "doc7"]
    ground_truth = GroundTruth(queries, query_ids, ground_truth_vects, ground_truth_doc_ids)
    ground_truth.update(updates_close_to_best_gt, update_doc_ids)

    assert ground_truth.ground_truth_doc_ids["query1"].tolist()[0] == "doc5"


def test_ground_truth_updates_all_qualifying_vectors_in_descending_order():
    queries = np.array([[1.0, 0.0]], dtype=np.float32)
    ground_truth_vects = np.array([[[0.7, 0.0], [0.6, 0.0]]], dtype=np.float32)
    ground_truth_doc_ids = {"query1": ["doc1", "doc2"]}
    ground_truth = GroundTruth(
        queries,
        ["query1"],
        ground_truth_vects,
        ground_truth_doc_ids,
    )

    ground_truth.update(
        np.array([[0.95, 0.0], [0.9, 0.0]], dtype=np.float32),
        ["doc3", "doc4"],
    )

    assert ground_truth.ground_truth_doc_ids["query1"].tolist() == ["doc3", "doc4"]
