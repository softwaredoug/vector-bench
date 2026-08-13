import numpy as np


def cos_sim(vector1: np.ndarray, vector2: np.ndarray) -> float:
    """Get a distance between two vectors based on cosine similarity, assuming they're normalized."""
    dotted = np.dot(vector1, vector2)
    assert ((-1.0 <= dotted <= 1.0)
            or np.isclose(dotted, -1)
            or np.isclose(dotted, 1.0)), f"Dot product {dotted} is out of range [-1, 1]"
    dotted = max(-1.0, min(1.0, dotted))  # Clamp to [-1, 1] to avoid numerical issues
    return dotted


def norm(vectors: np.ndarray | list[float] | list[list[float]]) -> np.ndarray:
    """Return a normalized vector."""
    if isinstance(vectors, list):
        vectors = np.array(vectors)

    flatten = False
    if vectors.ndim == 1:
        flatten = True
        vectors = vectors.reshape(1, -1)

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1  # Avoid division by zero
    normed = vectors / norms
    if flatten:
        return normed.flatten()
    return normed
