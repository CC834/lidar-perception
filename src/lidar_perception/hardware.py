"""Small adapter boundary for optional live YDLIDAR drivers."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from .filtering import polar_to_cartesian


class LidarDriver(Protocol):
    """Interface expected from a live 360-degree scanner driver."""

    @property
    def available(self) -> bool: ...

    def connect(self) -> bool: ...

    def start_scan(self) -> None: ...

    def get_data(self) -> NDArray[np.float64]: ...

    def stop_scan(self) -> None: ...

    def disconnect(self) -> None: ...


def distances_to_points(distances_mm: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert a driver's 360 distance bins to finite Cartesian points."""
    distances = np.asarray(distances_mm, dtype=float)
    angles = np.arange(len(distances), dtype=float)
    valid = np.isfinite(distances) & (distances > 0) & (distances < 32_768)
    return polar_to_cartesian(angles[valid], distances[valid])


def iter_scans(driver: LidarDriver) -> Iterator[NDArray[np.float64]]:
    """Yield scans until the caller stops iteration."""
    while True:
        if driver.available:
            yield distances_to_points(driver.get_data())

