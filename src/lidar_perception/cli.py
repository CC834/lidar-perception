"""Command-line interface for offline scans, recorded tracks, and the demo."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .io import load_detection_frames, load_points, select_nearest
from .materials import (
    evaluate_distance_generalization,
    evaluate_feature_ablation,
    evaluate_material_classifier,
    load_material_experiments,
)
from .pipeline import PerceptionPipeline, PipelineConfig
from .tracking import ConstantVelocityKalmanFilter
from .visualization import (
    create_demo_figure,
    create_material_replay,
    create_material_study_figure,
    create_model_diagnostics_figure,
    plot_processed_scan,
    plot_track,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Surface-response experiments and 2D LIDAR perception"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    demo = commands.add_parser("demo", help="run the hardware-free portfolio demo")
    demo.add_argument("--output", type=Path, default=Path("pipeline-demo.png"))

    materials = commands.add_parser(
        "materials", help="evaluate the recorded surface-material experiments"
    )
    materials.add_argument("--data", type=Path, default=Path("data/materials"))
    materials.add_argument("--output", type=Path, default=Path("material-study.png"))

    report = commands.add_parser(
        "report", help="regenerate the complete hardware-free material report"
    )
    report.add_argument("--data", type=Path, default=Path("data/materials"))
    report.add_argument("--output-dir", type=Path, default=Path("docs/images"))

    scan = commands.add_parser("scan", help="filter and cluster a captured point cloud")
    scan.add_argument("input", type=Path)
    scan.add_argument("--output", type=Path, default=Path("scan.png"))
    scan.add_argument("--max-distance", type=float, default=1_500.0)
    scan.add_argument("--eps", type=float, default=80.0)
    scan.add_argument("--min-samples", type=int, default=5)

    track = commands.add_parser("track", help="track the nearest recorded detection")
    track.add_argument("input", type=Path)
    track.add_argument("--output", type=Path, default=Path("track.png"))
    track.add_argument("--drop-every", type=int, default=0, help="simulate every nth missed frame")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "demo":
        metrics = create_demo_figure(args.output)
        print(f"Saved demo to {args.output}")
        print(
            "Pipeline summary: "
            f"{metrics['raw_points']} raw -> {metrics['filtered_points']} filtered, "
            f"{metrics['clusters']} clusters, tracking RMSE "
            f"{metrics['tracking_rmse_mm']:.1f} mm"
        )
        return 0

    if args.command == "materials":
        features = load_material_experiments(args.data)
        evaluation = evaluate_material_classifier(features)
        create_material_study_figure(features, evaluation, args.output)
        print(f"Saved material study to {args.output}")
        print(
            f"{evaluation.samples} rotations, cross-distance accuracy "
            f"{evaluation.accuracy:.1%}, majority baseline "
            f"{evaluation.majority_baseline:.1%}"
        )
        return 0

    if args.command == "report":
        features = load_material_experiments(args.data)
        evaluation = evaluate_material_classifier(features)
        ablations = evaluate_feature_ablation(features)
        generalization = evaluate_distance_generalization(features)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        create_material_study_figure(
            features,
            evaluation,
            args.output_dir / "material-study.png",
        )
        create_model_diagnostics_figure(
            ablations,
            generalization,
            evaluation.accuracy,
            args.output_dir / "model-diagnostics.png",
        )
        create_material_replay(
            evaluation,
            args.data,
            args.output_dir / "material-replay.gif",
        )
        print(
            f"Generated report in {args.output_dir}: {evaluation.samples} rotations, "
            f"{evaluation.accuracy:.1%} cross-distance accuracy"
        )
        return 0

    if args.command == "scan":
        pipeline = PerceptionPipeline(
            PipelineConfig(
                max_distance_mm=args.max_distance,
                cluster_eps_mm=args.eps,
                cluster_min_samples=args.min_samples,
            )
        )
        result = pipeline.process(load_points(args.input))
        plot_processed_scan(result, args.output)
        print(
            f"Saved {args.output}: {len(result.filtered_points)} filtered points, "
            f"{len(result.clusters)} clusters"
        )
        return 0

    if args.command == "track":
        frames = load_detection_frames(args.input)
        tracker = ConstantVelocityKalmanFilter()
        measurements: list[np.ndarray | None] = []
        estimates = []
        for index, frame in enumerate(frames, start=1):
            measurement = select_nearest(frame.detections)
            if args.drop_every > 0 and index > 1 and index % args.drop_every == 0:
                measurement = None
            measurements.append(measurement)
            estimates.append(tracker.step(measurement, frame.timestamp))
        plot_track(measurements, estimates, args.output)
        print(f"Saved {args.output}: tracked {len(frames)} frames")
        return 0

    raise AssertionError("unhandled command")


if __name__ == "__main__":
    raise SystemExit(main())
