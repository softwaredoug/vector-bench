"""Ground truth queries for search replay."""
from typing import Sequence
import numpy as np


def _ground_truth_thresholds(
    queries: np.ndarray,
    ground_truth_vects: np.ndarray,
) -> np.ndarray:
    """Calculate each query's current top-k inclusion threshold."""
    return np.einsum("nd,nd->n", queries, ground_truth_vects[:, -1, :])


class GroundTruth:
    """Updatable ground truth."""

    def __init__(self,
                 queries: np.ndarray,   # N test queries by D dimensions
                 query_ids: Sequence[str],   # N test query ids
                 ground_truth_vects: np.ndarray | None,  # N test queries, by K, by D dimensions
                 ground_truth_doc_ids: dict[str, list[str]]):  # Optional mapping of query id to relevant doc ids
        self.queries = np.asarray(queries, dtype=np.float32)
        self.query_ids = np.asarray([str(query_id) for query_id in query_ids])

        # For every query id -> list of document ids that are considered relevant for that query
        self.ground_truth_vects = ground_truth_vects
        self.thresholds = (
            _ground_truth_thresholds(self.queries, ground_truth_vects)
            if ground_truth_vects is not None
            else np.empty(0, dtype=np.float32)
        )
        self.ground_truth_doc_ids = {
            query_id: np.asarray(ground_truth_doc_ids[query_id])
            for query_id in self.query_ids
        }

    def update(self,
               updated_vects,  # M updated vects by D dimensions
               updated_doc_ids: list[str]):  # Doc ids for each updated vect
        if self.ground_truth_vects is None:
            raise ValueError("Ground-truth vectors are required for updates")
        # Which vects violate which queries threshold?
        # Make an MxN matrix of dot products between updated vectors and queries, then compare to thresholds
        if updated_vects.ndim != 2 or updated_vects.shape[1] != self.queries.shape[1]:
            raise ValueError(
                f"Updated vectors must be a 2D array with the same number of dimensions as queries. "
                f"Expected shape (M, {self.queries.shape[1]}), got {updated_vects.shape}."
            )
        if len(updated_doc_ids) != updated_vects.shape[0]:
            raise ValueError(
                f"Length of updated_doc_ids must match the number of updated vectors. "
                f"Expected {updated_vects.shape[0]}, got {len(updated_doc_ids)}."
            )
        dots = updated_vects @ self.queries.T
        thresholds_violated = dots > self.thresholds
        q_thresholds_violated = np.any(thresholds_violated, axis=0)
        upds_per_query = np.argwhere(q_thresholds_violated).flatten()
        upd_doc_ids = np.array(updated_doc_ids)

        # Mark q_thresholds_violated if updated_doc_ids in ground truth
        # And directly update the vector
        for doc_id in updated_doc_ids:
            for query_idx, query_id in enumerate(self.query_ids):
                # Find doc ids in current ground truth for query id
                doc_id_idx = np.where(self.ground_truth_doc_ids[query_id] == doc_id)[0]
                if len(doc_id_idx) > 0:
                    q_thresholds_violated[query_idx] = True
                    # Update ground truth vect in place
                    upd_vect_idx = np.where(upd_doc_ids == doc_id)[0][0]
                    self.ground_truth_vects[query_idx,
                                            doc_id_idx, :] = updated_vects[upd_vect_idx]

        idx = 0
        for query_id in self.query_ids[q_thresholds_violated]:
            # Update the ground truth vectors for this query with the new vectors that violate the threshold
            # Overwrite mininum, resort
            idx_of_updates = upds_per_query[idx]
            relevant_updates = thresholds_violated[:, idx_of_updates]
            relevant_updates_vects = updated_vects[relevant_updates]
            relevant_update_doc_ids = upd_doc_ids[relevant_updates]
            current_vects = self.ground_truth_vects[idx_of_updates]
            current_doc_ids = self.ground_truth_doc_ids[query_id]
            candidate_vects = np.concatenate(
                (current_vects, relevant_updates_vects), axis=0
            )
            candidate_doc_ids = np.concatenate(
                (current_doc_ids, relevant_update_doc_ids), axis=0
            )

            # Keep rankings in descending similarity order and retain top-k.
            candidate_scores = candidate_vects @ self.queries[idx_of_updates]
            sorted_indices = np.argsort(-candidate_scores, kind="stable")[: len(current_vects)]
            self.ground_truth_vects[idx_of_updates] = candidate_vects[sorted_indices]
            self.ground_truth_doc_ids[query_id] = candidate_doc_ids[sorted_indices]
            self.thresholds[idx_of_updates] = candidate_scores[sorted_indices[-1]]

            idx += 1

    def doc_ids(self, query_id: str) -> list[str]:
        """Return the current ranked document IDs for a query."""
        if query_id not in self.ground_truth_doc_ids:
            raise ValueError(f"Query id {query_id} not found in ground truth.")
        return self.ground_truth_doc_ids[query_id].tolist()

    def recall(self,
               query_id: str,
               result_doc_ids: list[str]) -> float:
        """Calculate recall for a single query."""
        if query_id not in self.ground_truth_doc_ids:
            raise ValueError(f"Query id {query_id} not found in ground truth.")
        relevant_doc_ids = set(self.ground_truth_doc_ids[query_id])
        if not relevant_doc_ids:
            return 0.0
        retrieved_relevant_doc_ids = relevant_doc_ids.intersection(result_doc_ids)
        recall_value = len(retrieved_relevant_doc_ids) / len(relevant_doc_ids)
        return recall_value
