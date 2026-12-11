import numpy as np
from tqdm import tqdm
import h5py

from dataclasses import dataclass
from .serve import MAX_TOP_K, serve
from .utils.settings import env_int
import sys


def greedy_search(query: np.ndarray,
                  start_idx: int,
                  vectors: np.ndarray,
                  adjacencies: list[list[int]]):
    """ Pick closest each iteration and keep going. """
    curr_idx = start_idx
    curr_neighbors = adjacencies[curr_idx]
    best_sim = vectors[curr_idx] @ query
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


@dataclass
class GraphIndex:

    doc_ids: list[str]
    vectors: np.ndarray
    adjacencies: list[list[int]]

    @staticmethod
    def index(
        doc_ids: h5py.Dataset,
        vectors: h5py.Dataset,
    ) -> "GraphIndex":
        rows, _ = vectors.shape
        links_per_insert = env_int("GREEDY_LINKS_PER_INSERT", 10)

        all_doc_ids = []
        all_vectors = np.empty((rows, vectors.shape[1]), dtype=np.float32)
        adjacencies = []

        for doc_id, vector in tqdm(
            zip(doc_ids, vectors), file=sys.stdout, total=rows, desc="Indexing", unit="doc"
        ):
            doc_id = doc_id.decode() if isinstance(doc_id, bytes) else str(doc_id)
            all_doc_ids.append(doc_id)
            all_vectors[len(all_doc_ids) - 1] = vector.astype(np.float32)
            curr_idx = len(all_doc_ids) - 1
            adjacencies.append([])

            if len(all_doc_ids) == 1:
                continue

            # Brute force find closest
            sim_to_others = vectors[:len(all_doc_ids) - 1] @ vector

            adjacents = np.argsort(sim_to_others)[-links_per_insert:]
            for adj_idx in adjacents:
                adjacencies[adj_idx].append(curr_idx)
                adjacencies[curr_idx].append(adj_idx)

        return GraphIndex(
            doc_ids=all_doc_ids,
            vectors=all_vectors,
            adjacencies=adjacencies
        )

    def query(
        self, query_vector: np.ndarray, top_k: int | None = MAX_TOP_K
    ) -> list[tuple[int, str, float]]:
        """Beam search from root to get nearest neighbors."""
        if top_k is None or top_k <= 0:
            top_k = MAX_TOP_K

        results = []
        seen = set()
        for _ in range(env_int("GREEDY_RESTARTS", 1000)):
            random_start = np.random.randint(0, len(self.vectors))
            closest_sim, closest_idx = greedy_search(query_vector, random_start, self.vectors, self.adjacencies)
            if closest_idx in seen:
                continue
            results.append((closest_sim, closest_idx))
            seen.add(closest_idx)

        # Sort results by similarity score and return top_k results
        results.sort(key=lambda x: x[0], reverse=True)

        results_with_rank_and_doc_ids = []
        for rank, (score, idx) in enumerate(results[:top_k]):
            doc_id = self.doc_ids[idx]
            results_with_rank_and_doc_ids.append((rank, doc_id, score))
            if rank + 1 >= top_k:
                break
        return results_with_rank_and_doc_ids


def main(argv=None) -> None:
    """Run the naive index with the shared standalone server."""
    serve(GraphIndex, argv)


if __name__ == "__main__":
    main()
