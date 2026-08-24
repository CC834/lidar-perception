"""Optional live demo for a separately installed, licensed YDLIDAR X2 driver."""

from __future__ import annotations

import argparse
import importlib

import matplotlib.pyplot as plt

from lidar_perception.hardware import iter_scans
from lidar_perception.pipeline import PerceptionPipeline, PipelineConfig


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="/dev/ttyUSB0")
    parser.add_argument("--driver-module", default="ydlidar_x2")
    args = parser.parse_args()

    try:
        driver_module = importlib.import_module(args.driver_module)
        driver_class = driver_module.YDLidarX2
    except (ImportError, AttributeError) as error:
        raise SystemExit(
            "Install a licensed YDLidarX2-compatible driver or provide it with "
            "--driver-module. The legacy driver was intentionally not redistributed."
        ) from error

    driver = driver_class(args.port)
    if not driver.connect():
        raise SystemExit(f"Could not connect to LIDAR on {args.port}")

    pipeline = PerceptionPipeline(
        PipelineConfig(
            max_distance_mm=1_500.0,
            angle_start_deg=-45.0,
            angle_end_deg=45.0,
            cluster_eps_mm=80.0,
            cluster_min_samples=5,
        )
    )
    figure, axis = plt.subplots(figsize=(8, 6))
    plt.ion()
    driver.start_scan()
    try:
        for points in iter_scans(driver):
            result = pipeline.process(points)
            axis.clear()
            if len(result.filtered_points):
                axis.scatter(
                    result.filtered_points[:, 0],
                    result.filtered_points[:, 1],
                    c=result.labels,
                    cmap="tab10",
                    s=14,
                )
            if result.selected_target is not None:
                axis.scatter(*result.selected_target, marker="*", s=180, color="#e4572e")
            axis.set(xlim=(0, 1_500), ylim=(-750, 750), xlabel="x (mm)", ylabel="y (mm)")
            axis.grid(alpha=0.2)
            figure.canvas.draw_idle()
            plt.pause(0.01)
    except KeyboardInterrupt:
        return 0
    finally:
        driver.stop_scan()
        driver.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())
