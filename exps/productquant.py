"""A deliberately simple brute-force vector search application performing product quantization."""

from dataclasses import dataclass

import h5py
import numpy as np
from tqdm import tqdm

from .serve import MAX_TOP_K, serve
from .utils.settings import env_int
from sklearn.cluster import KMeans


# The benchmark provides full-size embeddings, but this demo intentionally
# uses only a small prefix so the search implementation stays straightforward.
DEFAULT_DIMENSIONS = 384 // 2

# Number of centroids in subvector space of
# each codebook
NUM_CENTROIDS = 256

# Number of samples to PCA
NUM_SAMPLES = 1000


def fit_kmeans(sub_vector_space, num_centroids=NUM_CENTROIDS):
    kmeans = KMeans(n_clusters=num_centroids,
                    n_init=10,  # pyright: ignore[reportArgumentType]
                    random_state=42)
    kmeans.fit(sub_vector_space)
    return kmeans


def fit_vectors(sub_vectors, num_samples=NUM_SAMPLES):
    dimensions = sub_vectors.shape[1]
    all_kmeans = []
    for dim in range(dimensions):
        sub_vectors_sampled = sub_vectors[:num_samples, dim, :]
        kmeans = fit_kmeans(sub_vectors_sampled)
        all_kmeans.append(kmeans)
    return all_kmeans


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
        dimensions: int | None = None,
    ) -> "ProductQuantIndex":
        """Build an index from original document vectors."""
        if dimensions is None:
            dimensions = env_int("PQ_SUBVECTORS", DEFAULT_DIMENSIONS)
        if dimensions <= 0:
            raise ValueError("dimensions must be greater than zero")

        rows, orig_dims = vectors.shape
        if orig_dims % dimensions != 0:
            raise ValueError(
                f"dimensions must equally divide the original dimensions ({orig_dims})"
            )
        num_samples = min(rows, env_int("PQ_NUM_SAMPLES", NUM_SAMPLES))
        num_centroids = env_int("PQ_CENTROIDS", NUM_CENTROIDS)
        if num_centroids > num_samples:
            raise ValueError("PQ_CENTROIDS cannot exceed the number of training rows")
        subvector_dims = orig_dims // dimensions
        index_doc_ids = []
        samples = np.empty(shape=(num_samples, dimensions, subvector_dims), dtype=np.float32)
        all_kmeans = []

        # Gather samples
        for idx, vector in enumerate(vectors[:num_samples]):
            as_subvector = vector.reshape(-1, subvector_dims)
            samples[idx] = as_subvector

        # Create a kmeans for each subvector dimension
        for dim in range(dimensions):
            sub_vector_space = samples[:, dim, :]
            kmeans = fit_kmeans(sub_vector_space, num_centroids)
            all_kmeans.append(kmeans)

        # Fit to samples first
        as_fit_to_centroid = []
        for doc_id, vector in tqdm(
            zip(doc_ids, vectors), total=rows, desc="Indexing", unit="doc"
        ):
            as_subvector = vector.reshape(-1, subvector_dims)
            index_doc_ids.append(
                doc_id.decode() if isinstance(doc_id, bytes) else str(doc_id)
            )
            subspace_codes = []
            for dim in range(dimensions):
                kmeans = all_kmeans[dim]
                closest_centroids = kmeans.predict(as_subvector[dim, :].reshape(1, -1))
                subspace_codes.append(closest_centroids[0])
            as_fit_to_centroid.append(subspace_codes)

        return ProductQuantIndex(
            doc_ids=index_doc_ids,
            fit_to_centroids=np.array(as_fit_to_centroid, dtype=np.int32),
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
        query_as_subvectors = query_vector.reshape(self.dimensions, -1)
        all_centroids = []
        for dim in range(self.dimensions):
            kmeans = self.trained_kmeans[dim]
            all_centroids.append(kmeans.cluster_centers_)

        # For every subspace,
        # x ... every centroid
        # x ... every dimensions
        all_centroids = np.array(all_centroids)

        # Now dot product each 96-dimensional subvector with its corresponding 256 centroids
        # lookup = np.einsum(
        #     "md,mkd->mk",
        #     query_as_subvectors,
        #     all_centroids,
        #  )
        # Above is a fancy way of doing:
        lookup = np.empty(all_centroids.shape[:2], dtype=np.float32)
        for dim in range(self.dimensions):
            subvector = query_as_subvectors[dim]
            centroids = all_centroids[dim]
            dot_products = subvector @ centroids.T
            lookup[dim] = dot_products  # Now holds a list of Dot product to every k-means centroid

        dim_keys = np.arange(self.dimensions)[None, :],

        # Get distance to each document via the document centroid
        # Lookup closest centroid vector for each subvector of each document, and sum the scores across all dimensions
        scores = lookup[
            dim_keys,
            self.fit_to_centroids
        ][0].sum(axis=1)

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
