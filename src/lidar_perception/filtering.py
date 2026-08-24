"""Coordinate conversion and deterministic point-cloud filters."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def as_points(points: ArrayLike) -> FloatArray:
    """Return *points* as an ``(n, 2)`` floating-point array."""
    array = np.asarray(points, dtype=float)
    if array.size == 0:
        return np.empty((0, 2), dtype=float)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError("points must have shape (n, 2)")
    return array


def polar_to_cartesian(angles_deg: ArrayLike, distances_mm: ArrayLike) -> FloatArray:
    """Convert matching polar measurements into ``[x, y]`` millimetres."""
    angles = np.asarray(angles_deg, dtype=float)
    distances = np.asarray(distances_mm, dtype=float)
    if angles.shape != distances.shape:
        raise ValueError("angles and distances must have matching shapes")
    radians = np.deg2rad(angles)
    return np.column_stack((distances * np.cos(radians), distances * np.sin(radians)))


def distances_from_origin(points: ArrayLike) -> FloatArray:
    """Calculate Euclidean distance from the sensor origin."""
    return np.linalg.norm(as_points(points), axis=1)


def filter_by_range(
    points: ArrayLike,
    *,
    min_distance_mm: float = 10.0,
    max_distance_mm: float = 1_500.0,
) -> FloatArray:
    """Remove non-finite points and points outside the configured radial range."""
    if min_distance_mm < 0 or max_distance_mm <= min_distance_mm:
        raise ValueError("distance limits must satisfy 0 <= min < max")
    array = as_points(points)
    finite = np.isfinite(array).all(axis=1)
    distances = np.linalg.norm(array, axis=1)
    keep = finite & (distances >= min_distance_mm) & (distances <= max_distance_mm)
    return array[keep]


def filter_by_angle(
    points: ArrayLike,
    *,
    start_deg: float = -45.0,
    end_deg: float = 45.0,
) -> FloatArray:
    """Keep points inside a sensor-relative angle window, including wrap-around."""
    array = as_points(points)
    angles = np.rad2deg(np.arctan2(array[:, 1], array[:, 0]))
    start = ((start_deg + 180.0) % 360.0) - 180.0
    end = ((end_deg + 180.0) % 360.0) - 180.0
    if start <= end:
        keep = (angles >= start) & (angles <= end)
    else:
        keep = (angles >= start) | (angles <= end)
    return array[keep]


def remove_reference_points(
    points: ArrayLike,
    reference_points: ArrayLike,
    *,
    tolerance_mm: float = 20.0,
) -> FloatArray:
    """Remove points close to a recorded static background such as a wall."""
    if tolerance_mm <= 0:
        raise ValueError("tolerance_mm must be positive")
    array = as_points(points)
    reference = as_points(reference_points)
    if len(array) == 0 or len(reference) == 0:
        return array.copy()
    squared_distance = np.sum((array[:, None, :] - reference[None, :, :]) ** 2, axis=2)
    keep = np.min(squared_distance, axis=1) > tolerance_mm**2
    return array[keep]

