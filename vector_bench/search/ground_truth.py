"""Ground truth queries and corpus updates for search replay."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


class GroundTruth:
    """Own the benchmark corpus and its current query rankings."""

    def __init__(
        self,
        queries: np.ndarray,
        query_ids: Sequence[str],
        doc_ids: Sequence[str] | None,
        vectors: np.ndarray | None,
        initial_doc_ids: dict[str, list[str]],
        top_k: int,
    ) -> None:
        self.queries = np.asarray(queries, dtype=np.float32)
        self.query_ids = np.asarray([str(query_id) for query_id in query_ids])
        if self.queries.ndim != 2 or len(self.queries) != len(self.query_ids):
            raise ValueError("Query IDs and vectors must have matching 2D rows")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        self.top_k = top_k

        unique_query_indices = list(
            dict.fromkeys(str(query_id) for query_id in self.query_ids)
        )
        first_indices = [
            next(index for index, query_id in enumerate(self.query_ids) if query_id == query_id_value)
            for query_id_value in unique_query_indices
        ]
        self._ranking_query_ids = np.asarray(unique_query_indices)
        self._ranking_queries = self.queries[first_indices]
        self.doc_ids = (
            np.asarray([str(doc_id) for doc_id in doc_ids])
            if doc_ids is not None
            else None
        )
        self.vectors = (
            np.asarray(vectors, dtype=np.float32).copy()
            if vectors is not None
            else None
        )
        if self.doc_ids is None or self.vectors is None:
            self._doc_index_by_id: dict[str, int] = {}
            self.ranking_indices = None
            self._fallback_doc_ids = {
                query_id: np.asarray(initial_doc_ids[query_id])
                for query_id in self._ranking_query_ids
            }
            return
        if self.vectors.ndim != 2 or len(self.doc_ids) != len(self.vectors):
            raise ValueError("Corpus IDs and vectors must have matching 2D rows")
        if self.vectors.shape[1] != self.queries.shape[1]:
            raise ValueError("Corpus and query vectors must have matching dimensions")
        self._doc_index_by_id = {
            doc_id: index for index, doc_id in enumerate(self.doc_ids)
        }
        self.ranking_indices = np.asarray(
            [
                [
                    self._doc_index_by_id[doc_id]
                    for doc_id in initial_doc_ids[query_id][:top_k]
                ]
                for query_id in self._ranking_query_ids
            ],
            dtype=np.intp,
        )
        self._fallback_doc_ids = {}

    def update(
        self,
        procedure: str,
        rng: np.random.Generator,
        update_count: int,
    ) -> tuple[list[str], np.ndarray]:
        """Generate a batch of corpus updates without applying it."""
        if self.doc_ids is None or self.vectors is None:
            raise ValueError("Corpus vectors are required for updates")
        if procedure not in {"none", "random", "tweak"}:
            raise ValueError("procedure must be none, random, or tweak")
        if update_count <= 0:
            raise ValueError("update_count must be greater than zero")

        corpus_indices = rng.integers(len(self.doc_ids), size=update_count)
        selected = self.vectors[corpus_indices]
        if procedure == "none":
            updated = selected.copy()
        elif procedure == "random":
            updated = rng.normal(
                size=(update_count, self.vectors.shape[1])
            ).astype(np.float32)
            updated /= np.linalg.norm(updated, axis=1, keepdims=True)
        else:
            updated = selected.copy()
            dimensions = rng.integers(self.vectors.shape[1], size=update_count)
            updated[np.arange(update_count), dimensions] += 0.01
            updated /= np.linalg.norm(updated, axis=1, keepdims=True)
        return [str(doc_id) for doc_id in self.doc_ids[corpus_indices]], updated

    def apply_updates(
        self,
        updated_doc_ids: Sequence[str],
        updated_vectors: np.ndarray,
    ) -> None:
        """Apply successful corpus updates and rescore affected queries."""
        if self.doc_ids is None or self.vectors is None:
            raise ValueError("Corpus vectors are required for updates")
        updated_vectors = np.asarray(updated_vectors, dtype=np.float32)
        if (
            updated_vectors.ndim != 2
            or updated_vectors.shape[1] != self.vectors.shape[1]
        ):
            raise ValueError("Updated vectors must match corpus dimensions")
        if len(updated_doc_ids) != len(updated_vectors):
            raise ValueError("Updated IDs and vectors must have matching rows")
        # One update batch can contain the same document more than once. Its last
        # value is what the student index retains, so use that value for ranking.
        final_updates = {
            str(doc_id): vector
            for doc_id, vector in zip(updated_doc_ids, updated_vectors)
        }
        update_ids = list(final_updates)
        update_vectors = np.asarray(
            [final_updates[doc_id] for doc_id in update_ids],
            dtype=np.float32,
        )
        indices = np.asarray(
            [self._doc_index_by_id[doc_id] for doc_id in update_ids],
            dtype=np.intp,
        )
        assert self.ranking_indices is not None
        ranked_vectors = self.vectors[self.ranking_indices]
        thresholds = np.einsum(
            "qd,qd->q",
            self._ranking_queries,
            ranked_vectors[:, -1, :],
        )
        update_scores = self._ranking_queries @ update_vectors.T
        affected = np.any(update_scores > thresholds[:, np.newaxis], axis=1)
        affected |= np.isin(self.ranking_indices, indices).any(axis=1)
        self.vectors[indices] = updated_vectors
        self._recompute_rankings(np.flatnonzero(affected))

    def _recompute_rankings(self, query_indices: np.ndarray) -> None:
        if self.vectors is None or self.ranking_indices is None:
            return
        if not len(query_indices):
            return
        scores = self._ranking_queries[query_indices] @ self.vectors.T
        candidate_indices = np.argpartition(scores, -self.top_k, axis=1)[
            :, -self.top_k:
        ]
        candidate_scores = np.take_along_axis(scores, candidate_indices, axis=1)
        order = np.argsort(-candidate_scores, axis=1, kind="stable")
        self.ranking_indices[query_indices] = np.take_along_axis(
            candidate_indices,
            order,
            axis=1,
        )

    def ranked_doc_ids(self, query_id: str) -> list[str]:
        """Return the current ranked document IDs for a query."""
        query_id = str(query_id)
        if self.ranking_indices is None or self.doc_ids is None:
            if query_id not in self._fallback_doc_ids:
                raise ValueError(f"Query id {query_id} not found in ground truth.")
            return self._fallback_doc_ids[query_id].tolist()
        query_index = np.flatnonzero(self._ranking_query_ids == query_id)
        if not query_index.size:
            raise ValueError(f"Query id {query_id} not found in ground truth.")
        return self.doc_ids[self.ranking_indices[query_index[0]]].tolist()

    def recall(self, query_id: str, result_doc_ids: list[str]) -> float:
        """Calculate recall for a single query."""
        relevant_doc_ids = set(self.doc_ids_for_query(query_id))
        if not relevant_doc_ids:
            return 0.0
        return len(relevant_doc_ids.intersection(result_doc_ids)) / len(relevant_doc_ids)

    def doc_ids_for_query(self, query_id: str) -> list[str]:
        """Return ranked IDs through the public ground-truth interface."""
        return self.ranked_doc_ids(str(query_id))
