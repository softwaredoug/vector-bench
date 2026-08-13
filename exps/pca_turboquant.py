"""PCA followed by centered binary and random-projection quantization."""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import sys
from typing import ClassVar

import h5py
import numpy as np
from tqdm import tqdm

from .isotropy import buffered_limits, coordinate_variances, graph_coords, graph_eigen
from .serve import MAX_TOP_K, serve


DEFAULT_DIMENSIONS = 60
NUM_SAMPLES = 100_000


def pca(
    vectors: np.ndarray, n_components: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return PCA components and the input-coordinate mean."""
    mean = vectors.mean(axis=0)
    centered = vectors - mean
    covariance = np.cov(centered, rowvar=False).astype(np.float32)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, order]
    return eigenvectors[:, :n_components], mean


def random_projection_matrix(dimensions: int) -> np.ndarray:
    """Generate one random projection vector for each reduced dimension."""
    return np.random.randn(dimensions, dimensions).astype(np.float32)


@dataclass
class PCATurboQuantIndex:
    """PCA-reduced vectors stored as centered binary signatures."""

    doc_ids: list[str]
    packed_index: np.ndarray
    pca_components: np.ndarray
    pca_mean: np.ndarray
    means: np.ndarray
    projections: np.ndarray
    dimensions: int
    graph_isotropy: ClassVar[bool] = False

    @staticmethod
    def index(
        doc_ids: h5py.Dataset,
        vectors: h5py.Dataset,
        dimensions: int = DEFAULT_DIMENSIONS,
    ) -> "PCATurboQuantIndex":
        """Fit PCA and build the binary quantized index."""
        print("Begin PCA TurboQuant indexing with", vectors.shape[0], "documents and", vectors.shape[1], "dimensions")
        if dimensions <= 0:
            raise ValueError("dimensions must be greater than zero")

        rows, original_dimensions = vectors.shape
        if original_dimensions < dimensions:
            raise ValueError(
                f"vectors must contain at least {dimensions} dimensions"
            )

        pca_sample = vectors[: min(NUM_SAMPLES, rows)]
        print("Fitting PCA on", pca_sample.shape[0], "samples with", original_dimensions, "dimensions")
        pca_components, pca_mean = pca(pca_sample, dimensions)
        projections = random_projection_matrix(768)

        if PCATurboQuantIndex.graph_isotropy:
            sample = vectors[: min(NUM_SAMPLES, rows)]
            reduced_sample = (sample - pca_mean) @ pca_components
            coordinate_values = np.concatenate(
                [coordinate_variances(sample), coordinate_variances(reduced_sample)]
            )
            coordinate_limits = buffered_limits(coordinate_values)
            graph_coords(sample, "graph_coord_before.png", y_limits=coordinate_limits)
            graph_eigen(sample, "graph_eigen_before.png")
            graph_coords(
                reduced_sample, "graph_coord_after.png", y_limits=coordinate_limits
            )
            graph_eigen(reduced_sample, "graph_eigen_after.png")

        reduced_vectors = np.empty((rows, dimensions), dtype=np.float32)
        means = np.zeros(dimensions, dtype=np.float32)
        index_doc_ids = []
        print("Indexing", rows, "documents with", dimensions, "dimensions")
        for row, (doc_id, vector) in enumerate(
            tqdm(
                zip(doc_ids, vectors),
                file=sys.stdout,
                total=rows,
                desc="Indexing",
                unit="doc",
                disable=not sys.stdout.isatty(),
            )
        ):
            reduced = (vector - pca_mean) @ pca_components
            reduced_vectors[row] = reduced
            means += reduced
            index_doc_ids.append(
                doc_id.decode() if isinstance(doc_id, bytes) else str(doc_id)
            )

        means /= rows
        packed_index = np.empty(
            (rows, (2 * dimensions + 7) // 8), dtype=np.uint8
        )
        for row, reduced in enumerate(reduced_vectors):
            centered = reduced - means
            bits = np.concatenate([centered >= 0, centered @ projections >= 0])
            packed_index[row] = np.packbits(bits)

        return PCATurboQuantIndex(
            index_doc_ids,
            packed_index=packed_index,
            pca_components=pca_components,
            pca_mean=pca_mean,
            means=means,
            projections=projections,
            dimensions=dimensions,
        )

    def query(
        self, query_vector: np.ndarray, top_k: int | None = MAX_TOP_K
    ) -> list[tuple[int, str, float]]:
        """Return ranked document IDs and Hamming distances."""
        if len(query_vector) < len(self.pca_mean):
            raise ValueError(
                "Query vector must contain at least "
                f"{len(self.pca_mean)} dimensions"
            )

        reduced = (query_vector[: len(self.pca_mean)] - self.pca_mean) @ self.pca_components
        centered = reduced - self.means
        packed_query = np.packbits(
            np.concatenate([centered >= 0, centered @ self.projections >= 0])
        )
        distances = np.bitwise_count(
            np.bitwise_xor(self.packed_index, packed_query)
        ).sum(axis=1)
        ranked_indexes = np.argsort(distances, kind="stable")
        if top_k is not None:
            ranked_indexes = ranked_indexes[:top_k]
        return [
            (
                rank,
                self.doc_ids[int(document_index)],
                float(distances[int(document_index)]),
            )
            for rank, document_index in enumerate(ranked_indexes, start=1)
        ]


def main(argv: Sequence[str] | None = None) -> None:
    """Run the PCA TurboQuant server."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--graph-isotropy", action="store_true")
    args, serve_argv = parser.parse_known_args(argv)
    PCATurboQuantIndex.graph_isotropy = args.graph_isotropy
    serve(PCATurboQuantIndex, serve_argv)


if __name__ == "__main__":
    main()
