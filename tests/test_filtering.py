import numpy as np
import pytest

from lidar_perception.filtering import (
    filter_by_angle,
    filter_by_range,
    polar_to_cartesian,
    remove_reference_points,
)


def test_polar_to_cartesian() -> None:
    points = polar_to_cartesian([0, 90, 180], [100, 100, 100])
    np.testing.assert_allclose(points, [[100, 0], [0, 100], [-100, 0]], atol=1e-10)


def test_range_filter_rejects_invalid_points() -> None:
    points = [[0, 0], [100, 0], [2_000, 0], [np.nan, 4]]
    np.testing.assert_array_equal(
        filter_by_range(points, min_distance_mm=10, max_distance_mm=1_000),
        [[100, 0]],
    )


def test_angle_filter_supports_front_window() -> None:
    points = polar_to_cartesian([-60, -20, 20, 60], [100] * 4)
    assert len(filter_by_angle(points, start_deg=-45, end_deg=45)) == 2


def test_reference_filter_removes_wall_returns() -> None:
    points = [[100, 100], [205, 200], [400, 400]]
    remaining = remove_reference_points(points, [[200, 200]], tolerance_mm=10)
    np.testing.assert_array_equal(remaining, [[100, 100], [400, 400]])


def test_invalid_range_configuration_is_rejected() -> None:
    with pytest.raises(ValueError):
        filter_by_range([[1, 2]], min_distance_mm=100, max_distance_mm=50)

