"""Static plots suited to reports, READMEs, and portfolio pages."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .demo import synthetic_motion, synthetic_scan
from .pipeline import PerceptionPipeline, PipelineConfig, ProcessedScan
from .tracking import ConstantVelocityKalmanFilter, TrackEstimate


def _finish_figure(figure: plt.Figure, output: str | Path | None) -> None:
    figure.tight_layout()
    if output is None:
        plt.show()
    else:
        destination = Path(output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination, dpi=180, bbox_inches="tight")
        plt.close(figure)


def plot_processed_scan(scan: ProcessedScan, output: str | Path | None = None) -> None:
    figure, axis = plt.subplots(figsize=(8, 6))
    if len(scan.filtered_points):
        axis.scatter(
            scan.filtered_points[:, 0],
            scan.filtered_points[:, 1],
            c=scan.labels,
            cmap="tab10",
            s=16,
            alpha=0.75,
        )
    for cluster in scan.clusters:
        axis.scatter(*cluster.centroid, marker="x", s=90, linewidth=2, color="black")
    if scan.selected_target is not None:
        axis.scatter(
            *scan.selected_target,
            marker="*",
            s=220,
            color="#e4572e",
            label="selected target",
        )
    axis.scatter(0, 0, marker="^", s=90, color="#2b6cb0", label="sensor")
    axis.set(title="Filtered and clustered scan", xlabel="x (mm)", ylabel="y (mm)")
    axis.grid(alpha=0.25)
    axis.axis("equal")
    axis.legend()
    _finish_figure(figure, output)


def plot_track(
    measurements: list[np.ndarray | None],
    estimates: list[TrackEstimate],
    output: str | Path | None = None,
) -> None:
    figure, axis = plt.subplots(figsize=(8, 6))
    observed = np.asarray([item for item in measurements if item is not None])
    tracked = np.asarray([item.position for item in estimates])
    if len(observed):
        axis.scatter(observed[:, 0], observed[:, 1], s=30, alpha=0.6, label="measurements")
    axis.plot(tracked[:, 0], tracked[:, 1], color="#e4572e", linewidth=2, label="estimate")
    axis.set(title="Constant-velocity target track", xlabel="x (mm)", ylabel="y (mm)")
    axis.grid(alpha=0.25)
    axis.axis("equal")
    axis.legend()
    _finish_figure(figure, output)


def create_demo_figure(output: str | Path) -> dict[str, float | int]:
    """Render the complete pipeline and return reproducible summary metrics."""
    scan = PerceptionPipeline(
        PipelineConfig(max_distance_mm=1_200.0, cluster_eps_mm=55.0, cluster_min_samples=6)
    ).process(synthetic_scan())

    motion = synthetic_motion()
    tracker = ConstantVelocityKalmanFilter(
        process_variance=35.0,
        measurement_variance=18.0**2,
    )
    estimates = [tracker.step(sample.measurement, sample.timestamp) for sample in motion]

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].scatter(scan.raw_points[:, 0], scan.raw_points[:, 1], s=10, alpha=0.55)
    axes[0].set(title=f"Raw returns ({len(scan.raw_points)})", xlabel="x (mm)", ylabel="y (mm)")

    axes[1].scatter(
        scan.filtered_points[:, 0],
        scan.filtered_points[:, 1],
        c=scan.labels,
        cmap="tab10",
        s=14,
        alpha=0.75,
    )
    for cluster in scan.clusters:
        axes[1].scatter(*cluster.centroid, marker="x", color="black", s=80, linewidth=2)
    if scan.selected_target is not None:
        axes[1].scatter(*scan.selected_target, marker="*", color="#e4572e", s=180)
    axes[1].set(
        title=f"Filtered + DBSCAN ({len(scan.clusters)} clusters)",
        xlabel="x (mm)",
        ylabel="y (mm)",
    )

    truth = np.asarray([sample.truth for sample in motion])
    observed = np.asarray(
        [sample.measurement for sample in motion if sample.measurement is not None]
    )
    tracked = np.asarray([estimate.position for estimate in estimates])
    axes[2].plot(truth[:, 0], truth[:, 1], "--", color="black", label="ground truth")
    axes[2].scatter(observed[:, 0], observed[:, 1], s=24, alpha=0.55, label="measurements")
    axes[2].plot(tracked[:, 0], tracked[:, 1], color="#e4572e", linewidth=2, label="estimate")
    missing_indices = [
        index for index, sample in enumerate(motion) if sample.measurement is None
    ]
    missing_positions = tracked[missing_indices]
    axes[2].scatter(
        missing_positions[:, 0],
        missing_positions[:, 1],
        marker="x",
        s=60,
        color="#2b6cb0",
        label="prediction only",
    )
    axes[2].set(title="Tracking through dropouts", xlabel="x (mm)", ylabel="y (mm)")
    axes[2].legend(fontsize=8)

    for axis in axes:
        axis.grid(alpha=0.2)
        axis.axis("equal")
    _finish_figure(figure, output)

    measurement_errors = [
        np.linalg.norm(sample.measurement - sample.truth)
        for sample in motion
        if sample.measurement is not None
    ]
    tracking_errors = [
        np.linalg.norm(estimate.position - sample.truth)
        for estimate, sample in zip(estimates, motion, strict=True)
    ]
    return {
        "raw_points": len(scan.raw_points),
        "filtered_points": len(scan.filtered_points),
        "clusters": len(scan.clusters),
        "measurement_rmse_mm": float(np.sqrt(np.mean(np.square(measurement_errors)))),
        "tracking_rmse_mm": float(np.sqrt(np.mean(np.square(tracking_errors)))),
    }
