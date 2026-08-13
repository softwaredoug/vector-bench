"""Compute remex values and use them as values"""

from dataclasses import dataclass
import sys

import h5py
import numpy as np
from tqdm import tqdm

import os
from .serve import MAX_TOP_K, serve
from scipy.stats import norm


def lloyd_max(bits, dims):

    n_levels = 2**bits
    sigma = 1.0 / np.sqrt(dims)

    rv = norm(loc=0.0, scale=sigma)

    centroids = np.linspace(
        -3 * sigma,
        3 * sigma,
        n_levels,
    )
    bounds = np.zeros(n_levels + 1)

    for _ in range(300):
        bounds = np.concatenate([
            [-np.inf],
            (centroids[:-1] + centroids[1:]) / 2,
            [np.inf],
        ])

        for j in range(n_levels):
            lo, hi = bounds[j], bounds[j + 1]

            probability = rv.cdf(hi) - rv.cdf(lo)

            centroids[j] = (
                sigma**2
                * (rv.pdf(lo) - rv.pdf(hi))
                / probability
            )
    return bounds


@dataclass
class RemexVectorIndex:
    vectors: np.ndarray
    codebook: np.ndarray
    doc_ids: list[str]
    dimensions: int
    encode_query: bool

    @staticmethod
    def index(
        doc_ids: h5py.Dataset,
        vectors: h5py.Dataset,
    ) -> "RemexVectorIndex":
        num_bits = 8
        rows, orig_dims = vectors.shape
        codebook = lloyd_max(num_bits, orig_dims)

        encode_query = os.getenv("REMEQ_ENCODE_QUERY", "false").lower() == "true"

        all_encoded = np.empty((rows, orig_dims), dtype=np.int8)
        index_doc_ids = []

        for doc_id, vector in tqdm(
            zip(doc_ids, vectors), file=sys.stdout, total=rows, desc="Indexing", unit="doc"
        ):
            encoded = np.searchsorted(codebook, vector).astype(np.int16) - (2**(num_bits - 1))
            encoded = np.clip(encoded, -128, 127).astype(np.int8)
            index_doc_ids.append(
                doc_id.decode() if isinstance(doc_id, bytes) else str(doc_id)
            )
            all_encoded[len(index_doc_ids) - 1] = encoded
        return RemexVectorIndex(
            vectors=all_encoded,
            codebook=codebook,
            doc_ids=index_doc_ids,
            dimensions=orig_dims,
            encode_query=encode_query
        )

    def query(
        self, query_vector: np.ndarray, top_k: int | None = MAX_TOP_K
    ) -> list[tuple[int, str, float]]:
        """Return ranked document IDs and scores for one query vector."""
        if len(query_vector) < self.dimensions:
            raise ValueError(
                f"Query vector must contain at least {self.dimensions} dimensions"
            )

        if self.encode_query:
            query_vector = np.searchsorted(self.codebook, query_vector).astype(np.int16) - (2**(8 - 1))
            query_vector = np.clip(query_vector, -128, 127).astype(np.int8)

        # Approximate dot product with
        scores = self.vectors @ query_vector

        ranked_indexes = np.argsort(-scores, kind="stable")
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
    serve(RemexVectorIndex, argv)


if __name__ == "__main__":
    main()
