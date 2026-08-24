"""Readers for the cleaned format and both legacy project formats."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class DetectionFrame:
    timestamp: float
    detections: NDArray[np.float64]


_LEGACY_POINT = re.compile(
    r"X\s*:\s*(?P<x>-?[\d.]+)\s*mm\s*,\s*"
    r"Y\s*:\s*(?P<y>-?[\d.]+)\s*mm\s*,\s*"
    r"angle\s*:\s*(?P<angle>-?[\d.]+)\s*,\s*"
    r"dist\s*:\s*(?P<distance>-?[\d.]+)\s*cm",
    re.IGNORECASE,
)


def parse_legacy_log(text: str) -> NDArray[np.float64]:
    """Parse the text logs produced by the first project."""
    points = [(float(match["x"]), float(match["y"])) for match in _LEGACY_POINT.finditer(text)]
    if not points:
        raise ValueError("no LIDAR points found in legacy log")
    return np.asarray(points, dtype=float)


def load_points(path: str | Path) -> NDArray[np.float64]:
    """Load points from a legacy text log or JSON point collection."""
    source = Path(path)
    if source.suffix.lower() not in {".json", ".jsonl"}:
        return parse_legacy_log(source.read_text(encoding="utf-8"))

    payload = json.loads(source.read_text(encoding="utf-8"))
    records: Any = payload.get("data", payload) if isinstance(payload, dict) else payload
    points = []
    for record in records:
        if not isinstance(record, dict):
            continue
        x = record.get("x", record.get("X"))
        y = record.get("y", record.get("Y"))
        if x is not None and y is not None:
            points.append((float(x), float(y)))
    if not points:
        raise ValueError(f"no points found in {source}")
    return np.asarray(points, dtype=float)


def load_detection_frames(path: str | Path) -> list[DetectionFrame]:
    """Load normalized frames or the nested dataset produced by project 2."""
    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    records = payload.get("frames", payload) if isinstance(payload, dict) else payload
    frames: list[DetectionFrame] = []

    for record in records:
        nested = record.get("Dataset records") if isinstance(record, dict) else None
        if nested is not None:
            if not nested:
                continue
            timestamp = float(nested[0]["timestamp"])
            detections = [(float(item["x"]), float(item["y"])) for item in nested]
        else:
            timestamp = float(record["timestamp"])
            detections = [tuple(map(float, item)) for item in record["detections"]]
        frames.append(DetectionFrame(timestamp, np.asarray(detections, dtype=float)))

    if not frames:
        raise ValueError(f"no detection frames found in {source}")
    return frames


def select_nearest(detections: NDArray[np.float64]) -> NDArray[np.float64] | None:
    """Select the valid detection closest to the sensor."""
    if len(detections) == 0:
        return None
    finite = detections[np.isfinite(detections).all(axis=1)]
    if len(finite) == 0:
        return None
    return finite[np.argmin(np.linalg.norm(finite, axis=1))]

