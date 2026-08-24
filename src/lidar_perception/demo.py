"""Deterministic demo data for reviewers without LIDAR hardware."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class MotionSample:
    timestamp: float
    truth: NDArray[np.float64]
    measurement: NDArray[np.float64] | None


def synthetic_scan(seed: int = 7) -> NDArray[np.float64]:
    """Create two compact objects, a wall, and invalid long-range returns."""
    rng = np.random.default_rng(seed)
    near_object = rng.normal(loc=(430.0, 105.0), scale=(22.0, 18.0), size=(45, 2))
    far_object = rng.normal(loc=(690.0, -175.0), scale=(30.0, 24.0), size=(55, 2))
    wall_y = np.linspace(-420.0, 420.0, 65)
    wall = np.column_stack((rng.normal(930.0, 7.0, len(wall_y)), wall_y))
    outliers = rng.uniform((-1_800.0, -1_500.0), (1_800.0, 1_500.0), size=(28, 2))
    return np.vstack((near_object, far_object, wall, outliers))


def synthetic_motion(seed: int = 11, samples: int = 26) -> list[MotionSample]:
    """Create a moving target with noise and deterministic observation dropouts."""
    rng = np.random.default_rng(seed)
    missing = {7, 8, 16, 22}
    output = []
    for index in range(samples):
        timestamp = index * 0.2
        truth = np.array((180.0 + 52.0 * timestamp, -90.0 + 28.0 * timestamp))
        measurement = None if index in missing else truth + rng.normal(0.0, 18.0, 2)
        output.append(MotionSample(timestamp, truth, measurement))
    return output

