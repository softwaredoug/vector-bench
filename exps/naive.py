"""A deliberately simple brute-force vector search application."""

from dataclasses import dataclass
import sys

import h5py
import numpy as np
from tqdm import tqdm

from .serve import MAX_TOP_K, serve


@dataclass
class VectorIndex:
    """The in-memory document IDs and vectors used by the search server."""

    doc_ids_to_ords: dict[str, int]
    ords_to_doc_ids: dict[int, str]
    doc_vectors: np.ndarray

    @staticmethod
    def index(
        doc_ids: h5py.Dataset,
        vectors: h5py.Dataset,
    ) -> "VectorIndex":
        """Build an index from original document vectors."""

        rows, orig_dims = vectors.shape

        index = np.empty((rows, orig_dims), dtype=np.float32)
        doc_ids_to_ords = {}

        idx = 0
        for doc_id, vector in tqdm(
            zip(doc_ids, vectors), file=sys.stdout, total=rows, desc="Indexing", unit="doc"
        ):
            doc_id = doc_id.decode("utf-8") if isinstance(doc_id, bytes) else doc_id
            doc_ids_to_ords[doc_id] = idx

            idx += 1
            index[len(doc_ids_to_ords) - 1] = vector.astype(np.float32)

        return VectorIndex(
            doc_ids_to_ords,
            ords_to_doc_ids={v: k
                             for k, v in doc_ids_to_ords.items()},
            doc_vectors=index,
        )

    def query(
        self, query_vector: np.ndarray, top_k: int | None = MAX_TOP_K
    ) -> list[tuple[int, str, float]]:
        """Return ranked document IDs and scores for one query vector."""

        scores = self.doc_vectors @ query_vector.astype(np.float32, copy=False)
        if top_k is not None and 0 < top_k < len(scores):
            ranked_indexes = np.argpartition(scores, -top_k)[-top_k:]
            candidate_scores = scores[ranked_indexes]
            ranked_indexes = ranked_indexes[
                np.argsort(-candidate_scores, kind="stable")
            ]
        else:
            ranked_indexes = np.argsort(-scores, kind="stable")
        if top_k is not None:
            ranked_indexes = ranked_indexes[:top_k]
        return [
            (
                rank,
                self.ords_to_doc_ids[int(document_index)],
                float(scores[int(document_index)]),
            )
            for rank, document_index in enumerate(ranked_indexes, start=1)
        ]

    def update(self, doc_ids: list[str], vectors: list[np.ndarray]) -> None:
        """Replace multiple stored document vectors."""
        if len(doc_ids) != len(vectors):
            raise ValueError("Document IDs and vectors must have the same length")
        update_indices = []
        expected_dims = self.doc_vectors.shape[1]

        for doc_id, vector in zip(doc_ids, vectors):
            try:
                document_index = self.doc_ids_to_ords[doc_id.decode("utf-8") if isinstance(doc_id, bytes) else doc_id]
                update_indices.append(document_index)
            except KeyError as error:
                raise KeyError(f"Unknown document ID: {doc_id}") from error
            if vector.shape != (expected_dims,):
                raise ValueError(
                    f"Vector for document ID {doc_id} has incorrect shape: "
                    f"expected {(expected_dims,)}, got {vector.shape}"
                )

        # In place update
        self.doc_vectors[update_indices] = vectors


def main(argv=None) -> None:
    """Run the naive index with the shared standalone server."""
    serve(VectorIndex, argv)


if __name__ == "__main__":
    main()
