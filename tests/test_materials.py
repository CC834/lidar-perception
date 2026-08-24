from pathlib import Path

import pytest

from lidar_perception.materials import (
    CLASSIFICATION_FEATURE_NAMES,
    evaluate_distance_generalization,
    evaluate_feature_ablation,
    evaluate_material_classifier,
    load_material_experiments,
    parse_polar_returns,
    split_rotations,
)


def test_parser_and_rotation_split() -> None:
    text = "\n".join(
        [
            "X: 1 mm, Y: 2 mm, angle: 359, dist: 50 cm",
            "X: 1 mm, Y: 2 mm, angle: 0, dist: 51 cm",
        ]
    )
    rotations = split_rotations(parse_polar_returns(text))

    assert len(rotations) == 2
    assert rotations[1][0].distance_mm == 510


def test_real_material_dataset_and_grouped_evaluation() -> None:
    path = Path(__file__).parents[1] / "data" / "materials"
    features = load_material_experiments(path)
    evaluation = evaluate_material_classifier(features)

    assert evaluation.samples == len(features)
    assert evaluation.samples > 300
    assert evaluation.labels == ("cardboard", "clothing", "glass")
    assert {fold.held_out_standoff_cm for fold in evaluation.folds} == {24, 50, 100}
    assert evaluation.majority_baseline == pytest.approx(0.3344, abs=0.001)
    assert evaluation.accuracy > evaluation.majority_baseline
    assert len(evaluation.predictions) == evaluation.samples
    assert all(sum(prediction.scores) == pytest.approx(1) for prediction in evaluation.predictions)


def test_ablation_and_distance_diagnostics() -> None:
    path = Path(__file__).parents[1] / "data" / "materials"
    features = load_material_experiments(path)

    ablations = evaluate_feature_ablation(features, n_estimators=10)
    generalization = evaluate_distance_generalization(features, n_estimators=10)

    assert {item.removed_feature for item in ablations} == set(CLASSIFICATION_FEATURE_NAMES)
    assert generalization.accuracy.shape == (3, 3)
    assert all(
        generalization.accuracy[index, index] != generalization.accuracy[index, index]
        for index in range(3)
    )
