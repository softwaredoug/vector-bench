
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

# Number of samples to PCA
NUM_SAMPLES = 1000


def fit_kmeans(vectors, num_clusters: int):
    kmeans = KMeans(n_clusters=num_clusters,
                    n_init=10,  # pyright: ignore[reportArgumentType]
                    random_state=42)
    kmeans.fit(vectors)
    return kmeans


@dataclass
class ClusterIndex:
    """The in-memory document IDs and vectors used by the search server."""

    doc_ids: list[str]
    fit_to_centroids: np.ndarray
    trained_kmeans: KMeans
    vectors: np.ndarray

    @staticmethod
    def index(
        doc_ids: h5py.Dataset,
        vectors: h5py.Dataset,
    ) -> "ClusterIndex":
        """Build an index from original document vectors."""
        rows, orig_dims = vectors.shape
        num_samples = min(rows, env_int("IVF_NUM_SAMPLES", NUM_SAMPLES))
        num_clusters = env_int("IVF_CLUSTERS", 10)
        if num_clusters > num_samples:
            raise ValueError("IVF_CLUSTERS cannot exceed the number of training rows")
        index_doc_ids = []
        samples = np.empty(shape=(num_samples, orig_dims), dtype=np.float32)

        # Gather samples
        for idx, vector in enumerate(vectors[:num_samples]):
            samples[idx] = vector

        kmeans = fit_kmeans(samples, num_clusters=num_clusters)
        # Assign each vector a centraid

        # Fit to samples first
        as_fit_to_centroid = []
        for doc_id, vector in tqdm(
            zip(doc_ids, vectors), total=rows, desc="Indexing", unit="doc"
        ):
            index_doc_ids.append(
                doc_id.decode() if isinstance(doc_id, bytes) else str(doc_id)
            )
            centroid_index = kmeans.predict(vector.reshape(1, -1))[0]
            as_fit_to_centroid.append(centroid_index)

        return ClusterIndex(
            doc_ids=index_doc_ids,
            fit_to_centroids=np.array(as_fit_to_centroid, dtype=np.int32),
            trained_kmeans=kmeans,
            vectors=np.array(vectors, dtype=np.float32)
        )

    def query(
        self, query_vector: np.ndarray, top_k: int | None = MAX_TOP_K
    ) -> list[tuple[int, str, float]]:
        """Return ranked document IDs and scores for one query vector."""
        # Predict the closest centroid for the query vector
        query_centroid_index = self.trained_kmeans.predict(query_vector.reshape(1, -1))[0]

        # Get mask for all vectors matching query_centroid_index
        matching_mask = self.fit_to_centroids == query_centroid_index

        # Brute force the rest
        matching_vectors = self.vectors[matching_mask]
        scores = matching_vectors @ query_vector
        idxs = np.argsort(-scores, kind="stable")

        if top_k is None:
            top_k = MAX_TOP_K

        results = []
        for idx in range(top_k):
            if idx >= len(scores):
                break
            score = scores[idxs[idx]]
            doc_id = self.doc_ids[np.where(matching_mask)[0][idxs[idx]]]
            results.append((idx, doc_id, float(score)))
        return results


def main(argv=None) -> None:
    """Run the naive index with the shared standalone server."""
    serve(ClusterIndex, argv)


if __name__ == "__main__":
    main()
