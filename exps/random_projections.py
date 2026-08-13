"""A deliberately simple brute-force vector search application performing binary quant (just signs)."""


from dataclasses import dataclass
import sys

import h5py
import numpy as np
from tqdm import tqdm

from .serve import MAX_TOP_K, serve


NUM_SAMPLES = 10000


def random_projection_matrix(dims: int, num_projections: int) -> np.ndarray:
    """Generate one random projection vector for each output dimension."""
    return np.random.randn(dims, num_projections).astype(np.float32)


@dataclass
class RandomProjectionsIndex:
    """The in-memory document IDs and vectors used by the search server."""

    doc_ids: list[str]
    packed_index: np.ndarray
    projections: np.ndarray

    @staticmethod
    def index(
        doc_ids: h5py.Dataset,
        vectors: h5py.Dataset,
    ) -> "RandomProjectionsIndex":
        rows, orig_dims = vectors.shape
        projections = random_projection_matrix(orig_dims, num_projections=orig_dims * 4)

        all_packed = []
        index_doc_ids = []

        for doc_id, vector in tqdm(
            zip(doc_ids, vectors), file=sys.stdout, total=rows, desc="Indexing", unit="doc"
        ):
            bits = np.concatenate(
                [(vector @ projections) >= 0]
            )
            packed = np.packbits(bits)
            index_doc_ids.append(
                doc_id.decode() if isinstance(doc_id, bytes) else str(doc_id)
            )
            all_packed.append(packed)
        all_packed = np.stack(all_packed, axis=0)

        return RandomProjectionsIndex(
            index_doc_ids,
            packed_index=all_packed,
            projections=projections,
        )

    def query(
        self, query_vector: np.ndarray, top_k: int | None = MAX_TOP_K
    ) -> list[tuple[int, str, float]]:
        packed = np.packbits(
            query_vector @ self.projections >= 0
        )
        # XOR + hamming
        xord = np.bitwise_xor(self.packed_index, packed)
        scores = np.bitwise_count(xord).sum(axis=1)  # count the number of differing bits

        # Return top N scores
        ranked_indexes = np.argsort(scores, kind="stable")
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
    serve(RandomProjectionsIndex, argv)


if __name__ == "__main__":
    main()
