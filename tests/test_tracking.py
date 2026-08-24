import pytest

from lidar_perception.tracking import ConstantVelocityKalmanFilter


def test_filter_learns_velocity_from_position_measurements() -> None:
    tracker = ConstantVelocityKalmanFilter(
        process_variance=0.1, measurement_variance=0.5, initial_variance=100
    )
    estimates = [tracker.step([10 * timestamp, 0], timestamp) for timestamp in range(6)]

    assert estimates[-1].velocity[0] == pytest.approx(10, abs=0.8)
    assert estimates[-1].velocity[1] == pytest.approx(0, abs=0.2)


def test_filter_predicts_when_observation_is_missing() -> None:
    tracker = ConstantVelocityKalmanFilter(measurement_variance=1)
    tracker.step([0, 0], 0.0)
    tracker.step([10, 0], 1.0)
    estimate = tracker.step(None, 2.0)

    assert not estimate.observed
    assert estimate.position[0] > 10


def test_timestamps_must_increase() -> None:
    tracker = ConstantVelocityKalmanFilter()
    tracker.step([0, 0], 1.0)
    with pytest.raises(ValueError):
        tracker.step([1, 0], 1.0)
