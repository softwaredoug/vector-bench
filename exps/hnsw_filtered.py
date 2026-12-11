
import numpy as np
from tqdm import tqdm
import h5py

from dataclasses import dataclass
from .serve import MAX_TOP_K, serve
from .utils.heap import MaxHeap
from .utils.settings import env_int
import sys
import random


DEFAULT_M = 64   # Max connections
DEFAULT_EF_CONSTRUCTION = 64  # Size of the dynamic list for the nearest neighbors during construction
DEFAULT_EF_SEARCH = 64  # Size of the dynamic list for the nearest neighbors during searching


def acorn_search(query: np.ndarray,
                 vectors: np.ndarray,
                 filters_match: np.ndarray,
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

    exploration_frontier = MaxHeap(heap=[(np.float32(sim), idx) for sim, idx in zip(sims, seed_idxs)],
                                   max_size=ef)
    visited = set(seed_idxs)
    adding = True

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
                if filters_match[idx]:
                    scored_ef_neighbors.append((np.float32(sim), idx))
                # Scan neighbor-of-neighbors
                neighbor_of_neighbors = adjacencies[idx]
                for neighbor_idx in neighbor_of_neighbors:
                    if neighbor_idx in visited:
                        continue
                    visited.add(neighbor_idx)
                    if filters_match[neighbor_idx]:
                        neighbor_sim = vectors[neighbor_idx] @ query
                        scored_ef_neighbors.append((np.float32(neighbor_sim), neighbor_idx))

                # print(f"Beam search: adding neighbor index {idx} with sim {sim}")

        for sim, idx in scored_ef_neighbors:
            adding = True
            exploration_frontier.pushpop((sim, idx))

    return exploration_frontier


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

    exploration_frontier = MaxHeap(heap=[(np.float32(sim), idx) for sim, idx in zip(sims, seed_idxs)],
                                   max_size=ef)
    visited = set(seed_idxs)
    adding = True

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
                # print(f"Beam search: adding neighbor index {idx} with sim {sim}")

        for sim, idx in scored_ef_neighbors:
            adding = True
            exploration_frontier.pushpop((sim, idx))

    return exploration_frontier


def greedy_search(query: np.ndarray,
                  start_idx: int,
                  vectors: np.ndarray,
                  adjacencies: list[list[int]]):
    """ Pick closest each iteration and keep going. """
    curr_idx = start_idx
    curr_neighbors = adjacencies[curr_idx]
    closest_sim = best_sim = vectors[curr_idx] @ query
    best_index = start_idx

    while True:
        sim_to_start = vectors[curr_neighbors] @ query
        closest_sim = np.max(sim_to_start)
        curr_idx = curr_neighbors[np.argmax(sim_to_start)]
        curr_neighbors = adjacencies[curr_idx]

        if closest_sim > best_sim:
            best_sim = closest_sim
            best_index = curr_idx
        else:
            break
    return best_sim, int(best_index)


def trim_adjacency(query_vector,
                   vectors, adjacency: list[int], m: int) -> list[int]:
    """Trim adjacency list to max m connections."""
    if len(adjacency) <= m:
        return adjacency
    # Naive trim by truncation
    # if len(adjacency) > m:
    #     return adjacency[:m]

    sims = vectors[adjacency] @ query_vector  # Compute similarities
    argsorted = np.argsort(sims)[-m:]  # Get indices of top m similarities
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
            adjacency[idx] = trim_adjacency(vectors[idx], vectors, adjacency[idx], m)
            adjacency[curr_idx].append(idx)

    adjacency[curr_idx] = trim_adjacency(query_vector, vectors, adjacency[curr_idx], m)
    return adjacency


def add_to_probes(probes: list[int],
                  probe_adjacencies: list[list[int]],
                  vectors: np.ndarray,
                  vector: np.ndarray,
                  idx: int,
                  max_links: int = DEFAULT_M):
    """Adds to probes with a greedy search."""
    probe_vectors = vectors[probes]
    _, best_index = greedy_search(vector, 0,
                                  probe_vectors, probe_adjacencies)

    probes.append(idx)
    probe_adjacencies.append([best_index])  # Add the best index as adjacency for the new probe
    probe_adjacencies[best_index].append(len(probes) - 1)  # Add the new probe as adjacency for the best index

    probe_vectors = vectors[probes]
    probe_adjacencies[best_index] = trim_adjacency(vector, probe_vectors, probe_adjacencies[best_index], max_links)
    probe_adjacencies[-1] = trim_adjacency(vector, probe_vectors, probe_adjacencies[-1], max_links)

    return probes, probe_adjacencies


@dataclass
class ACORNIndex:

    doc_ids: list[str]
    vectors: np.ndarray
    adjacencies_l0: list[list[int]]  # Fully connected graph

    probes: list[int]
    probe_adjacencies: list[list[int]]

    @staticmethod
    def index(
        doc_ids: h5py.Dataset,
        vectors: h5py.Dataset,
    ) -> "ACORNIndex":
        rows, _ = vectors.shape
        ef_construction = env_int("GRAPH_EF_CONSTRUCTION", DEFAULT_EF_CONSTRUCTION)
        max_links = env_int("GRAPH_M", DEFAULT_M)

        all_doc_ids = []
        all_vectors = np.empty((rows, vectors.shape[1]), dtype=np.float32)
        adjacencies_l0 = []

        start_indices = [0]

        # Initialize to have two probes to start with
        probes = [0, 1]
        probe_adjacencies = [[1], [0]]

        # Initiate random boolean to simulate filters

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
                                         ef=ef_construction + 1)
            connect(curr_adjacents,
                    curr_idx,
                    vectors=all_vectors[:len(all_doc_ids)],
                    adjacency=adjacencies_l0,
                    m=max_links)
            if random.random() < 0.1 and curr_idx not in probes:  # Randomly add to probes with a 10% chance
                probes, probe_adjacencies = add_to_probes(probes, probe_adjacencies,
                                                          vectors=all_vectors[:len(all_doc_ids)],
                                                          vector=vector,
                                                          idx=curr_idx,
                                                          max_links=max_links)

        return ACORNIndex(
            doc_ids=all_doc_ids,
            vectors=all_vectors,
            adjacencies_l0=adjacencies_l0,
            probes=probes,
            probe_adjacencies=probe_adjacencies
        )

    def query(
        self, query_vector: np.ndarray, top_k: int | None = MAX_TOP_K
    ) -> list[tuple[int, str, float]]:
        """Beam search from root to get nearest neighbors."""
        if top_k is None or top_k <= 0:
            top_k = MAX_TOP_K

        # Random filters match / dont match
        filters_match = np.random.choice([True, False], size=len(self.vectors), p=[0.8, 0.2])

        # Greedy search probe space to find where to search fully-connected
        _, best_probe_idx = greedy_search(query_vector, 0,
                                          self.vectors[self.probes],
                                          self.probe_adjacencies)
        start_indices = [self.probes[best_probe_idx]]  # Start search from the best probe

        # Random probe
        # start_indices = [random.choice(self.probes)]  # Start search from a random probe

        # Now search fully connected seeded with our graph
        top_nodes = acorn_search(query_vector,
                                 vectors=self.vectors,
                                 filters_match=filters_match,
                                 start_indices=start_indices,
                                 adjacencies=self.adjacencies_l0,
                                 ef=env_int("GRAPH_EF_SEARCH", DEFAULT_EF_SEARCH))
        results = []
        for rank, (score, idx) in enumerate(top_nodes.sorted):
            doc_id = self.doc_ids[idx]
            results.append((rank, doc_id, score))
            if len(results) >= top_k:
                break
        return results


def main(argv=None) -> None:
    """Run the naive index with the shared standalone server."""
    serve(ACORNIndex, argv)


if __name__ == "__main__":
    main()
