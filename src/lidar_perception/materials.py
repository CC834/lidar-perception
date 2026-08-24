"""Surface-response analysis for distance-only 2D LIDAR captures."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

CLASSIFICATION_FEATURE_NAMES = (
    "return rate",
    "range standard deviation",
    "interquartile range",
    "median absolute deviation",
    "adjacent jitter",
    "discontinuity rate",
)


@dataclass(frozen=True)
class PolarReturn:
    angle_deg: float
    distance_mm: float


@dataclass(frozen=True)
class SurfaceFeatures:
    """Distance-only response features extracted from one sensor rotation."""

    material: str
    standoff_cm: int
    rotation: int
    return_rate: float
    median_range_mm: float
    standard_deviation_mm: float
    interquartile_range_mm: float
    median_absolute_deviation_mm: float
    adjacent_jitter_mm: float
    discontinuity_rate: float

    def classification_vector(self) -> list[float]:
        """Return features that exclude absolute range to reduce distance leakage."""
        return [
            self.return_rate,
            self.standard_deviation_mm,
            self.interquartile_range_mm,
            self.median_absolute_deviation_mm,
            self.adjacent_jitter_mm,
            self.discontinuity_rate,
        ]


@dataclass(frozen=True)
class FoldResult:
    held_out_standoff_cm: int
    accuracy: float
    samples: int


@dataclass(frozen=True)
class MaterialPrediction:
    sample: SurfaceFeatures
    predicted_material: str
    scores: tuple[float, ...]


@dataclass(frozen=True)
class MaterialEvaluation:
    labels: tuple[str, ...]
    folds: tuple[FoldResult, ...]
    accuracy: float
    majority_baseline: float
    confusion: NDArray[np.int64]
    samples: int
    predictions: tuple[MaterialPrediction, ...]


@dataclass(frozen=True)
class AblationResult:
    removed_feature: str
    accuracy: float
    change_from_full: float


@dataclass(frozen=True)
class DistanceGeneralization:
    standoffs_cm: tuple[int, ...]
    accuracy: NDArray[np.float64]


_POLAR_RETURN = re.compile(
    r"angle\s*:\s*(?P<angle>-?[\d.]+)\s*,\s*"
    r"dist\s*:\s*(?P<distance>-?[\d.]+)\s*cm",
    re.IGNORECASE,
)


def parse_polar_returns(text: str) -> list[PolarReturn]:
    """Parse angles and distances from the original experiment logs."""
    returns = [
        PolarReturn(float(match["angle"]), float(match["distance"]) * 10.0)
        for match in _POLAR_RETURN.finditer(text)
    ]
    if not returns:
        raise ValueError("no polar LIDAR returns found")
    return returns


def split_rotations(returns: list[PolarReturn]) -> list[list[PolarReturn]]:
    """Split a stream whenever its angle wraps from the end to the start of a scan."""
    if not returns:
        return []
    rotations: list[list[PolarReturn]] = []
    current: list[PolarReturn] = []
    previous_angle: float | None = None
    for sample in returns:
        if previous_angle is not None and sample.angle_deg < previous_angle - 180.0:
            rotations.append(current)
            current = []
        current.append(sample)
        previous_angle = sample.angle_deg
    if current:
        rotations.append(current)
    return rotations


def extract_surface_features(
    returns: list[PolarReturn],
    *,
    material: str,
    standoff_cm: int,
    roi_half_angle_deg: float = 25.0,
    min_range_mm: float = 100.0,
    max_range_mm: float = 8_000.0,
) -> list[SurfaceFeatures]:
    """Extract robust response features from the forward-facing region of each rotation."""
    features = []
    for rotation_index, rotation in enumerate(split_rotations(returns)):
        region = np.asarray(
            [
                sample.distance_mm
                for sample in rotation
                if sample.angle_deg <= roi_half_angle_deg
                or sample.angle_deg >= 360.0 - roi_half_angle_deg
            ],
            dtype=float,
        )
        if len(region) == 0:
            continue
        valid = region[(region >= min_range_mm) & (region <= max_range_mm)]
        if len(valid) < 5:
            continue
        median = float(np.median(valid))
        differences = np.diff(valid)
        features.append(
            SurfaceFeatures(
                material=material,
                standoff_cm=standoff_cm,
                rotation=rotation_index,
                return_rate=float(len(valid) / len(region)),
                median_range_mm=median,
                standard_deviation_mm=float(np.std(valid)),
                interquartile_range_mm=float(np.percentile(valid, 75) - np.percentile(valid, 25)),
                median_absolute_deviation_mm=float(np.median(np.abs(valid - median))),
                adjacent_jitter_mm=float(np.median(np.abs(differences))),
                discontinuity_rate=float(np.mean(np.abs(differences) > 100.0)),
            )
        )
    return features


def load_material_experiments(root: str | Path) -> list[SurfaceFeatures]:
    """Load ``<distance>cm/<material>.txt`` captures beneath *root*."""
    root_path = Path(root)
    output: list[SurfaceFeatures] = []
    for path in sorted(root_path.glob("*cm/*.txt")):
        match = re.fullmatch(r"(\d+)cm", path.parent.name)
        if match is None:
            continue
        output.extend(
            extract_surface_features(
                parse_polar_returns(path.read_text(encoding="utf-8")),
                material=path.stem.lower(),
                standoff_cm=int(match.group(1)),
            )
        )
    if not output:
        raise ValueError(f"no material captures found beneath {root_path}")
    return output


def evaluate_material_classifier(
    features: list[SurfaceFeatures],
    *,
    random_state: int = 42,
    n_estimators: int = 300,
    feature_indices: tuple[int, ...] | None = None,
) -> MaterialEvaluation:
    """Evaluate generalization by holding out every measurement distance in turn."""
    labels = tuple(sorted({item.material for item in features}))
    standoffs = sorted({item.standoff_cm for item in features})
    if len(labels) < 2 or len(standoffs) < 2:
        raise ValueError("evaluation requires multiple materials and standoff distances")

    matrix = np.asarray([item.classification_vector() for item in features], dtype=float)
    if feature_indices is not None:
        matrix = matrix[:, feature_indices]
    targets = np.asarray([item.material for item in features])
    groups = np.asarray([item.standoff_cm for item in features])
    predictions = np.empty(len(features), dtype=object)
    scores = np.zeros((len(features), len(labels)), dtype=float)
    folds = []

    for held_out in standoffs:
        training = groups != held_out
        testing = groups == held_out
        classifier = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=6,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=random_state,
        )
        classifier.fit(matrix[training], targets[training])
        predictions[testing] = classifier.predict(matrix[testing])
        fold_scores = classifier.predict_proba(matrix[testing])
        for class_index, label in enumerate(classifier.classes_):
            scores[testing, labels.index(label)] = fold_scores[:, class_index]
        folds.append(
            FoldResult(
                held_out_standoff_cm=held_out,
                accuracy=float(np.mean(predictions[testing] == targets[testing])),
                samples=int(np.sum(testing)),
            )
        )

    counts = [int(np.sum(targets == label)) for label in labels]
    return MaterialEvaluation(
        labels=labels,
        folds=tuple(folds),
        accuracy=float(np.mean(predictions == targets)),
        majority_baseline=max(counts) / len(targets),
        confusion=confusion_matrix(targets, predictions, labels=list(labels)),
        samples=len(features),
        predictions=tuple(
            MaterialPrediction(
                sample=sample,
                predicted_material=str(prediction),
                scores=tuple(map(float, sample_scores)),
            )
            for sample, prediction, sample_scores in zip(
                features, predictions, scores, strict=True
            )
        ),
    )


def evaluate_feature_ablation(
    features: list[SurfaceFeatures],
    *,
    random_state: int = 42,
    n_estimators: int = 300,
) -> tuple[AblationResult, ...]:
    """Measure cross-distance accuracy after removing each feature in turn."""
    full_accuracy = evaluate_material_classifier(
        features, random_state=random_state, n_estimators=n_estimators
    ).accuracy
    results = []
    for removed_index, feature_name in enumerate(CLASSIFICATION_FEATURE_NAMES):
        included = tuple(
            index
            for index in range(len(CLASSIFICATION_FEATURE_NAMES))
            if index != removed_index
        )
        accuracy = evaluate_material_classifier(
            features,
            random_state=random_state,
            n_estimators=n_estimators,
            feature_indices=included,
        ).accuracy
        results.append(
            AblationResult(
                removed_feature=feature_name,
                accuracy=accuracy,
                change_from_full=accuracy - full_accuracy,
            )
        )
    return tuple(results)


def evaluate_distance_generalization(
    features: list[SurfaceFeatures],
    *,
    random_state: int = 42,
    n_estimators: int = 300,
) -> DistanceGeneralization:
    """Train at one standoff and evaluate at each different standoff."""
    standoffs = tuple(sorted({item.standoff_cm for item in features}))
    if len(standoffs) < 2:
        raise ValueError("generalization evaluation requires multiple standoffs")
    matrix = np.asarray([item.classification_vector() for item in features], dtype=float)
    targets = np.asarray([item.material for item in features])
    groups = np.asarray([item.standoff_cm for item in features])
    accuracy = np.full((len(standoffs), len(standoffs)), np.nan, dtype=float)

    for train_index, train_standoff in enumerate(standoffs):
        classifier = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=6,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=random_state,
        )
        classifier.fit(matrix[groups == train_standoff], targets[groups == train_standoff])
        for test_index, test_standoff in enumerate(standoffs):
            if train_standoff == test_standoff:
                continue
            testing = groups == test_standoff
            accuracy[train_index, test_index] = float(
                np.mean(classifier.predict(matrix[testing]) == targets[testing])
            )
    return DistanceGeneralization(standoffs, accuracy)
