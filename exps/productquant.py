"""A deliberately simple brute-force vector search application performing product quantization."""

from dataclasses import dataclass
import sys

import h5py
import numpy as np
from tqdm import tqdm

from .serve import MAX_TOP_K, serve
from sklearn.cluster import KMeans


# The benchmark provides full-size embeddings, but this demo intentionally
# uses only a small prefix so the search implementation stays straightforward.
DEFAULT_DIMENSIONS = 384 // 3

# Number of centroids in subvector space of
# each codebook
NUM_CENTROIDS = 256

# Number of samples to PCA
NUM_SAMPLES = 100_000


def pca(X: np.ndarray, n_components: int) -> tuple[np.ndarray, np.ndarray]:
    """Perform Principal Component Analysis to reduce the dimensions of the vector."""
    mean = X.mean(axis=0)
    centered = X - mean

    # How each dimension varies with every other dimension
    covariance = np.cov(centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    return eigenvectors[:, :n_components], mean


def fit_kmeans(sub_vector_space):
    kmeans = KMeans(n_clusters=256, random_state=42).fit(sub_vector_space)
    kmeans.fit(sub_vector_space)
    return kmeans


def fit_vectors(sub_vectors):
    dimensions = sub_vectors.shape[1]
    all_kmeans = []
    as_fit_to_centroid = []
    for dim in range(dimensions):
        sub_vectors_sampled = sub_vectors[:NUM_SAMPLES, dim, :]
        kmeans = fit_kmeans(sub_vectors_sampled)
        all_kmeans.append(kmeans)
        as_fit_to_centroid.append(kmeans.predict(sub_vectors[:, dim, :]))
    return all_kmeans, as_fit_to_centroid


@dataclass
class ProductQuantIndex:
    """The in-memory document IDs and vectors used by the search server."""

    doc_ids: list[str]
    fit_to_centroids: np.ndarray
    dimensions: int
    trained_kmeans: list[KMeans]

    @staticmethod
    def index(
        doc_ids: h5py.Dataset,
        vectors: h5py.Dataset,
        dimensions: int = DEFAULT_DIMENSIONS,
    ) -> "ProductQuantIndex":
        """Build an index from original document vectors."""
        if dimensions <= 0:
            raise ValueError("dimensions must be greater than zero")

        rows, orig_dims = vectors.shape
        if orig_dims % dimensions != 0:
            raise ValueError(
                f"dimensions must equally divide the original dimensions ({orig_dims})"
            )
        subvector_dims = orig_dims // dimensions
        index_doc_ids = []
        sampled = np.empty(shape=(NUM_SAMPLES, dimensions, subvector_dims), dtype=np.float32)
        all_kmeans = []
        as_fit_to_centroid = []

        for doc_id, vector in tqdm(
            zip(doc_ids, vectors), file=sys.stdout, total=rows, desc="Indexing", unit="doc"
        ):
            as_subvector = vector.reshape(-1, subvector_dims)
            index_doc_ids.append(
                doc_id.decode() if isinstance(doc_id, bytes) else str(doc_id)
            )
            if len(index_doc_ids) < NUM_SAMPLES:
                sampled[len(index_doc_ids) - 1] = as_subvector
            if len(index_doc_ids) == NUM_SAMPLES:
                print("Fitting")
                all_kmeans, as_fit_to_centroid = fit_vectors(sampled)
            elif len(index_doc_ids) > NUM_SAMPLES:
                for dim in range(dimensions):
                    kmeans = all_kmeans[dim]
                    as_fit_to_centroid.append(kmeans.predict(as_subvector[dim, :].reshape(1, -1)))

        return ProductQuantIndex(
            doc_ids=index_doc_ids,
            fit_to_centroids=np.array(as_fit_to_centroid),
            dimensions=dimensions,
            trained_kmeans=all_kmeans
        )

    def query(
        self, query_vector: np.ndarray, top_k: int | None = MAX_TOP_K
    ) -> list[tuple[int, str, float]]:
        """Return ranked document IDs and scores for one query vector."""
        if len(query_vector) < self.dimensions:
            raise ValueError(
                f"Query vector must contain at least {self.dimensions} dimensions"
            )
        query_to_subvectors = query_vector.reshape(self.dimensions, -1)
        query_fit = np.array(
            [
                self.trained_kmeans[dim].predict(query_to_subvectors[dim, :].reshape(1, -1))
                for dim in range(self.dimensions)
            ]
        )

        scores = self.fit_to_centroids == query_fit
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
    serve(ProductQuantIndex, argv)


if __name__ == "__main__":
    main()
