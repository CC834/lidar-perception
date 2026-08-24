"""DBSCAN-based object detection for 2D point clouds."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.cluster import DBSCAN

from .filtering import as_points


@dataclass(frozen=True)
class Cluster:
    """A detected group of LIDAR returns."""

    label: int
    points: NDArray[np.float64]
    centroid: NDArray[np.float64]

    @property
    def distance_mm(self) -> float:
        return float(np.linalg.norm(self.centroid))


def cluster_points(
    points: ArrayLike,
    *,
    eps_mm: float = 80.0,
    min_samples: int = 5,
) -> tuple[NDArray[np.int64], list[Cluster]]:
    """Cluster points and return DBSCAN labels plus non-noise cluster summaries."""
    if eps_mm <= 0:
        raise ValueError("eps_mm must be positive")
    if min_samples < 2:
        raise ValueError("min_samples must be at least 2")
    array = as_points(points)
    if len(array) == 0:
        return np.empty(0, dtype=int), []

    labels = DBSCAN(eps=eps_mm, min_samples=min_samples).fit_predict(array)
    clusters = []
    for label in sorted(set(labels) - {-1}):
        members = array[labels == label]
        clusters.append(Cluster(label, members, members.mean(axis=0)))
    return labels.astype(int), clusters

