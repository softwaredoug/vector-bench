
"""A deliberately simple brute-force vector search application performing PCA."""

from dataclasses import dataclass
import sys

import h5py
import numpy as np
from tqdm import tqdm

from .serve import MAX_TOP_K, serve


NUM_SAMPLES = 10000


@dataclass
class Int8QuantVectorIndex:
    """The in-memory document IDs and vectors used by the search server."""

    doc_ids: list[str]
    int8_index: np.ndarray
    max_value: float

    @staticmethod
    def index(
        doc_ids: h5py.Dataset,
        vectors: h5py.Dataset,
    ) -> "Int8QuantVectorIndex":
        """Build an index from original document vectors."""
        rows, orig_dims = vectors.shape

        max_value = 0
        min_value = float('inf')
        for vector in vectors[:NUM_SAMPLES]:
            max_value = max(max_value, np.max(np.abs(vector)))
            min_value = min(min_value, np.min(vector))

        int8_index = np.empty((rows, orig_dims), dtype=np.int8)
        index_doc_ids = []

        for doc_id, vector in tqdm(
            zip(doc_ids, vectors), file=sys.stdout, total=rows, desc="Indexing", unit="doc"
        ):
            transformed = (vector / max_value) * 127
            transformed = np.clip(np.rint(transformed), -127, 127)
            index_doc_ids.append(
                doc_id.decode() if isinstance(doc_id, bytes) else str(doc_id)
            )
            int8_index[len(index_doc_ids) - 1] = transformed

        return Int8QuantVectorIndex(
            index_doc_ids,
            int8_index,
            max_value=max_value,
        )

    def query(
        self, query_vector: np.ndarray, top_k: int | None = MAX_TOP_K
    ) -> list[tuple[int, str, float]]:
        """Return ranked document IDs and scores for one query vector."""
        transformed = (query_vector / self.max_value) * 127
        # transformed = np.clip(np.rint(transformed), -127, 127)  # this loses information, perhaps needlessly at query time
        # print(f"Query transformation took {perf_counter() - start:.6f} seconds")
        scores = self.int8_index @ transformed
        # print(f"Query scoring took {perf_counter() - start:.6f} seconds")
        ranked_indexes = np.argsort(-scores, kind="stable")
        # print(f"Query ranking took {perf_counter() - start:.6f} seconds")
        if top_k is not None:
            ranked_indexes = ranked_indexes[:top_k]
        return [
            (
                rank,
                self.doc_ids[int(document_index)],
                float(scores[int(document_index)]),
            )
            for rank, document_index in enumerate(ranked_indexes, start=1)
        ]


def main(argv=None) -> None:
    """Run the naive index with the shared standalone server."""
    serve(Int8QuantVectorIndex, argv)


if __name__ == "__main__":
    main()
