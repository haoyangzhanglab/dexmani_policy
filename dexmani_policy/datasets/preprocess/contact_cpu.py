"""CordViP contact labels on CPU, parallelized over object points."""

import math

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray


@njit(parallel=True)
def cpu_scores(
    points: NDArray[np.float64], normals: NDArray[np.float64], hand: NDArray[np.float64]
) -> NDArray[np.float32]:
    """Reduce over all hand points while keeping only the current minimum for each object point."""
    frames, count, _ = points.shape
    scores = np.empty((frames, count), dtype=np.float32)
    for row in prange(frames * count):  # type: ignore[attr-defined]
        frame, index = row // count, row % count
        x, y, z = points[frame, index]
        nx, ny, nz = normals[frame, index]
        minimum = math.inf
        for j in range(hand.shape[1]):
            dx = hand[frame, j, 0] - x
            dy = hand[frame, j, 1] - y
            dz = hand[frame, j, 2] - z
            distance = math.sqrt(dx * dx + dy * dy + dz * dz)
            cosine = abs(dx * nx + dy * ny + dz * nz) / (distance + 1e-8)
            minimum = min(minimum, distance * math.exp(1 - cosine))
        scores[frame, index] = 2 / (1 + math.exp(10 * minimum))
    return scores
