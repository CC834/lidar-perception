"""Static plots suited to reports, READMEs, and portfolio pages."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .demo import synthetic_motion, synthetic_scan
from .materials import MaterialEvaluation, SurfaceFeatures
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


def create_material_study_figure(
    features: list[SurfaceFeatures],
    evaluation: MaterialEvaluation,
    output: str | Path,
) -> None:
    """Visualize measured surface responses and distance-held-out evaluation."""
    figure, axes = plt.subplots(2, 2, figsize=(12, 9))
    materials = list(evaluation.labels)
    standoffs = sorted({item.standoff_cm for item in features})
    colors = dict(zip(materials, ["#4c78a8", "#f58518", "#54a24b"], strict=False))

    for material in materials:
        means_return = []
        means_spread = []
        for standoff in standoffs:
            group = [
                item
                for item in features
                if item.material == material and item.standoff_cm == standoff
            ]
            means_return.append(np.mean([item.return_rate for item in group]))
            means_spread.append(np.mean([item.standard_deviation_mm for item in group]))
        axes[0, 0].plot(
            standoffs,
            means_return,
            marker="o",
            linewidth=2,
            color=colors[material],
            label=material,
        )
        axes[0, 1].plot(
            standoffs,
            means_spread,
            marker="o",
            linewidth=2,
            color=colors[material],
            label=material,
        )

    axes[0, 0].set(
        title="Valid return rate",
        xlabel="target standoff (cm)",
        ylabel="fraction of forward returns",
        ylim=(0.75, 1.02),
    )
    axes[0, 1].set(
        title="Range variation",
        xlabel="target standoff (cm)",
        ylabel="mean standard deviation (mm)",
    )
    axes[0, 0].legend()
    axes[0, 1].legend()

    fold_names = [f"hold out\n{fold.held_out_standoff_cm} cm" for fold in evaluation.folds]
    fold_accuracy = [fold.accuracy for fold in evaluation.folds]
    axes[1, 0].bar(fold_names, fold_accuracy, color="#4c78a8")
    axes[1, 0].axhline(
        evaluation.majority_baseline,
        color="#e4572e",
        linestyle="--",
        label=f"majority baseline ({evaluation.majority_baseline:.1%})",
    )
    axes[1, 0].set(
        title=f"Cross-distance accuracy: {evaluation.accuracy:.1%}",
        ylabel="accuracy",
        ylim=(0, 1),
    )
    axes[1, 0].legend()

    image = axes[1, 1].imshow(evaluation.confusion, cmap="Blues")
    for row in range(len(materials)):
        for column in range(len(materials)):
            axes[1, 1].text(
                column,
                row,
                int(evaluation.confusion[row, column]),
                ha="center",
                va="center",
            )
    axes[1, 1].set(
        title="Held-out-distance confusion matrix",
        xlabel="predicted material",
        ylabel="actual material",
        xticks=range(len(materials)),
        yticks=range(len(materials)),
        xticklabels=materials,
        yticklabels=materials,
    )
    figure.colorbar(image, ax=axes[1, 1], fraction=0.046, pad=0.04)

    for axis in axes.flat:
        axis.grid(alpha=0.2)
    figure.suptitle(
        "Can distance-only YDLIDAR X2 measurements distinguish surface material?",
        fontsize=15,
    )
    _finish_figure(figure, output)
