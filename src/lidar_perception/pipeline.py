"""Composition of filtering, clustering, and target selection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .clustering import Cluster, cluster_points
from .filtering import as_points, filter_by_angle, filter_by_range


@dataclass(frozen=True)
class PipelineConfig:
    min_distance_mm: float = 10.0
    max_distance_mm: float = 1_500.0
    angle_start_deg: float | None = None
    angle_end_deg: float | None = None
    cluster_eps_mm: float = 80.0
    cluster_min_samples: int = 5


@dataclass(frozen=True)
class ProcessedScan:
    raw_points: NDArray[np.float64]
    filtered_points: NDArray[np.float64]
    labels: NDArray[np.int64]
    clusters: list[Cluster]
    selected_target: NDArray[np.float64] | None


class PerceptionPipeline:
    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig()

    def process(self, points: ArrayLike) -> ProcessedScan:
        raw = as_points(points)
        filtered = filter_by_range(
            raw,
            min_distance_mm=self.config.min_distance_mm,
            max_distance_mm=self.config.max_distance_mm,
        )
        if self.config.angle_start_deg is not None or self.config.angle_end_deg is not None:
            if self.config.angle_start_deg is None or self.config.angle_end_deg is None:
                raise ValueError("both angle limits must be configured together")
            filtered = filter_by_angle(
                filtered,
                start_deg=self.config.angle_start_deg,
                end_deg=self.config.angle_end_deg,
            )
        labels, clusters = cluster_points(
            filtered,
            eps_mm=self.config.cluster_eps_mm,
            min_samples=self.config.cluster_min_samples,
        )
        selected = None
        if clusters:
            selected = min(clusters, key=lambda cluster: cluster.distance_mm).centroid.copy()
        return ProcessedScan(raw, filtered, labels, clusters, selected)

