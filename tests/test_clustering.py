import numpy as np

from lidar_perception.clustering import cluster_points


def test_dbscan_finds_two_clusters_and_ignores_noise() -> None:
    first = np.array([[0, 0], [1, 1], [2, 0], [1, -1]])
    second = first + np.array([100, 100])
    points = np.vstack((first, second, [[500, 500]]))

    labels, clusters = cluster_points(points, eps_mm=4, min_samples=3)

    assert len(clusters) == 2
    assert labels[-1] == -1
    np.testing.assert_allclose(clusters[0].centroid, [1, 0])

