"""Ground truth queries and corpus updates for search replay."""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import numpy as np

from time import perf_counter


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
        # Get doc_ids of all query ground truths
        all_query_top_doc_ids = [
            initial_doc_ids[query_id][:top_k] for query_id in self._ranking_query_ids
        ]
        self.all_query_top_doc_ids = set(all_doc_id for doc_ids in all_query_top_doc_ids for all_doc_id in doc_ids)
        self._ranking_queries = self.queries[first_indices]
        self.doc_ids = (
            np.asarray([str(doc_id) for doc_id in doc_ids])
            if doc_ids is not None
            else None
        )
        self.vectors = (
            np.asarray(vectors, dtype=np.float32)
            if vectors is not None
            else None
        )
        if self.doc_ids is None or self.vectors is None:
            _doc_index_by_id: dict[str, int] = {}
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
        _doc_index_by_id = {
            doc_id: index for index, doc_id in enumerate(self.doc_ids)
        }
        self.ranking_indices = np.asarray(
            [
                [
                    _doc_index_by_id[doc_id]
                    for doc_id in initial_doc_ids[query_id][:top_k]
                ]
                for query_id in self._ranking_query_ids
            ],
            dtype=np.intp,
        )
        self.legal_update_indices = np.setdiff1d(
            np.arange(len(self.doc_ids), dtype=np.intp),
            np.unique(self.ranking_indices),
        )
        self.legal_update_doc_ids = self.doc_ids[self.legal_update_indices]
        self._fallback_doc_ids = {}

    def update(
        self,
        procedure: str,
        rng: np.random.Generator,
        update_count: int,
    ) -> tuple[list[str], np.ndarray, np.ndarray]:
        """Generate a batch of corpus updates without applying it."""
        if self.doc_ids is None or self.vectors is None:
            raise ValueError("Corpus vectors are required for updates")
        if procedure not in {"none", "random", "tweak"}:
            raise ValueError("procedure must be none, random, or tweak")
        if update_count <= 0:
            raise ValueError("update_count must be greater than zero")

        corpus_indices = rng.choice(
            self.legal_update_indices,
            size=update_count,
            replace=False,
        )
        selected = self.vectors[corpus_indices]
        original = selected.copy()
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
        return (
            [str(doc_id) for doc_id in self.doc_ids[corpus_indices]],
            updated,
            original,
        )

    def brute_force_ground_truth(
        self,
        query_id: str
    ) -> np.ndarray:
        """Brute force the vector at query_id with the corpus and produce true top_n."""
        query_vector = self.queries[np.flatnonzero(self.query_ids == query_id)][0]
        vectors = cast(np.ndarray, self.vectors)
        dotted = vectors @ query_vector.T
        top_ids = np.argpartition(dotted, -self.top_k)[-self.top_k:]
        scores = dotted[top_ids]
        top_ids_desc = top_ids[np.argsort(-scores, kind="stable")]

        return top_ids_desc

    def apply_updates(
        self,
        corpus_indices: np.ndarray,
        updated_vectors: np.ndarray
    ):
        """Brute force apply updates."""
        start = perf_counter()
        vectors = cast(np.ndarray, self.vectors)
        ranking_indices = cast(np.ndarray, self.ranking_indices)
        vectors[corpus_indices] = updated_vectors

        for query_id in self._ranking_query_ids:
            top_ids_desc = self.brute_force_ground_truth(query_id)
            ranking_indices[np.flatnonzero(self._ranking_query_ids == query_id)] = top_ids_desc
        stop = perf_counter()
        print(f"Re-ranking all queries took {stop - start:.3f} seconds.")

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
