import numpy as np
from tqdm import tqdm
import h5py

from dataclasses import dataclass
from .serve import MAX_TOP_K, serve
from .utils.heap import MaxHeap
import sys
import random


DEFAULT_M = 16   # Max connections
DEFAULT_EF_CONSTRUCTION = 12  # Size of the dynamic list for the nearest neighbors during construction
DEFAULT_EF_SEARCH = 64  # Size of the dynamic list for the nearest neighbors during searching


def beam_search(query: np.ndarray,
                vectors: np.ndarray,
                adjacencies: list[list[int]],
                ef,
                start_indices: list[int] | np.ndarray) -> MaxHeap:

    if isinstance(start_indices, list):
        start_indices = np.array(start_indices)
    start_indices = start_indices[start_indices < len(vectors)]  # Filter out indices that are out of bounds
    # Seed with num_brute_force
    sims = vectors[start_indices] @ query
    seed_idxs = start_indices[np.argsort(sims)[-ef:]]  # Get the indices of the top ef similarities
    sims = np.sort(sims)[-ef:]  # Get the top ef similarities

    exploration_frontier = MaxHeap(
        heap=[(np.float32(sim), idx) for sim, idx in zip(sims, seed_idxs)],
        max_size=ef,
    )
    visited = set(seed_idxs)

    adding = True

    visited = set()

    while adding:
        adding = False
        scored_ef_neighbors = []
        for _, idx in exploration_frontier.items():
            adjacent_to_idx = adjacencies[idx]
            adjacent_vects = vectors[adjacent_to_idx]
            sims = adjacent_vects @ query

            for idx, sim in zip(adjacent_to_idx, sims):
                if idx in visited:
                    continue
                visited.add(idx)
                scored_ef_neighbors.append((np.float32(sim), idx))

        for sim, idx in scored_ef_neighbors:
            adding = True
            exploration_frontier.pushpop((sim, idx))

    return exploration_frontier


def trim_adjacency(query_vector,
                   vectors, adjacency: list[int], m: int) -> list[int]:
    """Trim adjacency list to max m connections."""
    if len(adjacency) <= m:
        return adjacency
    # Naive trim by truncation
    # if len(adjacency) > m:
    #     return adjacency[:m]

    sims = vectors[adjacency] @ query_vector  # Compute similarities
    max_sim = np.max(sims)
    sims_to_one = sims / max_sim  # Scale sims to [0, 1]

    # self sim within vectors
    self_sim = (vectors[adjacency] @ vectors[adjacency].T)
    total_self_sim = np.sum(self_sim, axis=1)
    max_total_self_sim = np.max(total_self_sim)

    scaled_sims = sims_to_one * max_total_self_sim  # Scale sims by max total self similarity
    combined_scores = (50 * scaled_sims) + (0 * total_self_sim)

    argsorted = np.argsort(combined_scores)[-m:]  # Get indices of top m similarities
    adjacency = [adjacency[i] for i in argsorted]

    # Trim least similar to query
    return adjacency


def connect(closest: MaxHeap,
            curr_idx: int,
            m: int,
            vectors: np.ndarray,
            adjacency: list[list[int]]):
    """Connect top k closest nodes to each other in the adjacency list."""
    query_vector = vectors[curr_idx]
    for _, idx in closest.sorted:
        if idx == curr_idx:
            continue
        if idx < len(adjacency):
            adjacency[idx].append(curr_idx)
            adjacency[idx] = trim_adjacency(query_vector, vectors, adjacency[idx], m)
            adjacency[curr_idx].append(idx)

    adjacency[curr_idx] = trim_adjacency(query_vector, vectors, adjacency[curr_idx], m)
    return adjacency


@dataclass
class GraphTrimmedIndex:

    doc_ids: list[str]
    vectors: np.ndarray
    adjacencies_l0: list[list[int]]  # Fully connected graph

    @staticmethod
    def index(
        doc_ids: h5py.Dataset,
        vectors: h5py.Dataset,
    ) -> "GraphTrimmedIndex":
        rows, _ = vectors.shape

        all_doc_ids = []
        all_vectors = np.empty((rows, vectors.shape[1]), dtype=np.float32)
        adjacencies_l0 = []

        start_indices = [random.randint(0, rows - 1) for _ in range(10)]

        for doc_id, vector in tqdm(
            zip(doc_ids, vectors), file=sys.stdout, total=rows, desc="Indexing", unit="doc"
        ):
            doc_id = doc_id.decode() if isinstance(doc_id, bytes) else str(doc_id)
            all_doc_ids.append(doc_id)
            all_vectors[len(all_doc_ids) - 1] = vector.astype(np.float32)
            curr_idx = len(all_doc_ids) - 1
            adjacencies_l0.append([])

            # Connect l0 per graph
            curr_adjacents = beam_search(vector, all_vectors[:len(all_doc_ids)],
                                         adjacencies_l0,
                                         start_indices=start_indices,
                                         ef=DEFAULT_EF_CONSTRUCTION + 1)
            connect(curr_adjacents,
                    curr_idx,
                    vectors=all_vectors[:len(all_doc_ids)],
                    adjacency=adjacencies_l0,
                    m=DEFAULT_M)

        return GraphTrimmedIndex(
            doc_ids=all_doc_ids,
            vectors=all_vectors,
            adjacencies_l0=adjacencies_l0,
        )

    def query(
        self, query_vector: np.ndarray, top_k: int | None = MAX_TOP_K
    ) -> list[tuple[int, str, float]]:
        """Beam search from root to get nearest neighbors."""
        if top_k is None or top_k <= 0:
            top_k = MAX_TOP_K

        start_indices = [random.randint(0, len(self.doc_ids)) for _ in range(50)]
        # Now search fully connected seeded with our graph
        top_nodes = beam_search(query_vector,
                                vectors=self.vectors,
                                start_indices=start_indices,
                                adjacencies=self.adjacencies_l0,
                                ef=DEFAULT_EF_SEARCH)
        results = []
        for rank, (score, idx) in enumerate(top_nodes.sorted):
            doc_id = self.doc_ids[idx]
            results.append((rank, doc_id, score))
            if len(results) >= top_k:
                break
        return results


def main(argv=None) -> None:
    """Run the naive index with the shared standalone server."""
    serve(GraphTrimmedIndex, argv)


if __name__ == "__main__":
    main()
