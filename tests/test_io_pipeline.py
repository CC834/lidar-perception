from pathlib import Path

import numpy as np

from lidar_perception.io import load_detection_frames, parse_legacy_log, select_nearest
from lidar_perception.pipeline import PerceptionPipeline, PipelineConfig


def test_legacy_text_log_parser() -> None:
    points = parse_legacy_log("X : 543.0 mm, Y: 9.5 mm, angle : 1, dist : 51.3 cm")
    np.testing.assert_array_equal(points, [[543.0, 9.5]])


def test_sample_dataset_loads() -> None:
    path = Path(__file__).parents[1] / "data" / "sample_track.json"
    frames = load_detection_frames(path)
    assert len(frames) == 11
    np.testing.assert_allclose(select_nearest(frames[0].detections), [236.102081, -33.028504])


def test_pipeline_selects_nearest_cluster() -> None:
    near = np.array([[100, 0], [102, 1], [98, -1], [101, 2]])
    far = near + [300, 100]
    result = PerceptionPipeline(
        PipelineConfig(cluster_eps_mm=10, cluster_min_samples=3)
    ).process(np.vstack((near, far, [[5_000, 0]])))

    assert len(result.clusters) == 2
    np.testing.assert_allclose(result.selected_target, near.mean(axis=0))

