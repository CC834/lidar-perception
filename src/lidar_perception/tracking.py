"""A constant-velocity Kalman filter with position-only observations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class TrackEstimate:
    timestamp: float
    position: NDArray[np.float64]
    velocity: NDArray[np.float64]
    observed: bool


class ConstantVelocityKalmanFilter:
    """Track ``[x, y, vx, vy]`` while measuring only ``[x, y]``."""

    def __init__(
        self,
        *,
        process_variance: float = 25.0,
        measurement_variance: float = 100.0,
        initial_variance: float = 1_000.0,
    ) -> None:
        if min(process_variance, measurement_variance, initial_variance) <= 0:
            raise ValueError("all variance values must be positive")
        self.state = np.zeros(4, dtype=float)
        self.covariance = np.eye(4, dtype=float) * initial_variance
        self.measurement_matrix = np.array(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=float
        )
        self.measurement_noise = np.eye(2, dtype=float) * measurement_variance
        self.process_variance = process_variance
        self.last_timestamp: float | None = None
        self.initialized = False

    @staticmethod
    def _transition(dt: float) -> NDArray[np.float64]:
        return np.array(
            [[1.0, 0.0, dt, 0.0], [0.0, 1.0, 0.0, dt], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            dtype=float,
        )

    def _process_noise(self, dt: float) -> NDArray[np.float64]:
        block = np.array(
            [[dt**4 / 4.0, dt**3 / 2.0], [dt**3 / 2.0, dt**2]], dtype=float
        ) * self.process_variance
        noise = np.zeros((4, 4), dtype=float)
        noise[np.ix_([0, 2], [0, 2])] = block
        noise[np.ix_([1, 3], [1, 3])] = block
        return noise

    def predict(self, dt: float) -> None:
        if dt <= 0:
            raise ValueError("dt must be positive")
        transition = self._transition(dt)
        self.state = transition @ self.state
        self.covariance = (
            transition @ self.covariance @ transition.T + self._process_noise(dt)
        )

    def update(self, position: ArrayLike) -> None:
        measurement = np.asarray(position, dtype=float)
        if measurement.shape != (2,) or not np.isfinite(measurement).all():
            raise ValueError("position must contain two finite values")
        innovation = measurement - self.measurement_matrix @ self.state
        innovation_covariance = (
            self.measurement_matrix @ self.covariance @ self.measurement_matrix.T
            + self.measurement_noise
        )
        gain = (
            self.covariance
            @ self.measurement_matrix.T
            @ np.linalg.inv(innovation_covariance)
        )
        self.state = self.state + gain @ innovation

        identity = np.eye(4)
        residual = identity - gain @ self.measurement_matrix
        self.covariance = (
            residual @ self.covariance @ residual.T
            + gain @ self.measurement_noise @ gain.T
        )

    def step(self, measurement: ArrayLike | None, timestamp: float) -> TrackEstimate:
        """Advance to *timestamp* and optionally incorporate a position measurement."""
        if self.last_timestamp is not None and timestamp <= self.last_timestamp:
            raise ValueError("timestamps must be strictly increasing")

        observed = measurement is not None
        if not self.initialized:
            if measurement is None:
                raise ValueError("the first step requires a measurement")
            initial = np.asarray(measurement, dtype=float)
            if initial.shape != (2,) or not np.isfinite(initial).all():
                raise ValueError("measurement must contain two finite values")
            self.state[:2] = initial
            self.initialized = True
        else:
            self.predict(timestamp - self.last_timestamp)  # type: ignore[operator]
            if measurement is not None:
                self.update(measurement)

        self.last_timestamp = float(timestamp)
        return TrackEstimate(
            timestamp=float(timestamp),
            position=self.state[:2].copy(),
            velocity=self.state[2:].copy(),
            observed=observed,
        )

