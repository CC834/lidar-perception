# 2D LIDAR Perception and Object Tracking

A reproducible Python pipeline that turns 360-degree LIDAR returns into tracked object positions.
It combines range and angle filtering, DBSCAN clustering, nearest-target selection, and a
constant-velocity Kalman filter that continues predicting through missing measurements.

![Filtering, clustering, and tracking pipeline](docs/images/pipeline-demo.png)

This repository is a clean consolidation of two earlier sensor-processing prototypes. The original
lab scripts have been rewritten as reusable modules, the Kalman observation model has been
corrected, and a hardware-free demo is included so the result can be evaluated without a sensor.

## Highlights

- Converts polar LIDAR measurements into Cartesian millimetres.
- Filters invalid, out-of-range, out-of-angle, and recorded background returns.
- Detects objects with configurable DBSCAN parameters.
- Selects the closest cluster as a target.
- Tracks `[x, y, vx, vy]` while observing only `[x, y]`.
- Predicts target motion when observations are missing.
- Reads both legacy project formats and the normalized dataset format.
- Keeps live hardware integration behind a small, replaceable driver interface.

## Quick start

Python 3.10 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
lidar-perception demo --output docs/images/pipeline-demo.png
pytest
```

The demo is deterministic and does not require hardware. It currently processes 193 simulated raw
returns into 176 range-valid points and three clusters, then tracks a moving target through four
deliberately dropped observations. On the fixed demo seed, tracking RMSE is 14.7 mm.

## Commands

Run the complete portfolio demo:

```bash
lidar-perception demo --output pipeline-demo.png
```

Filter and cluster a captured JSON point cloud or one of the old text logs:

```bash
lidar-perception scan path/to/scan.json --max-distance 1500 --eps 80 --output scan.png
```

Track the nearest detection in the included recorded dataset, optionally simulating every fourth
observation as missing:

```bash
lidar-perception track data/sample_track.json --drop-every 4 --output track.png
```

## Design

```text
sensor or captured file
        |
        v
polar-to-Cartesian conversion
        |
        v
range / angle / background filtering
        |
        v
DBSCAN clustering --> cluster centroids --> nearest-target selection
                                               |
                                               v
                               constant-velocity Kalman filter
                                               |
                                               v
                                  visualization / dataset output
```

The tracker uses a four-dimensional state vector but a two-dimensional measurement matrix. This is
important: velocity is inferred from successive positions rather than incorrectly supplied as a
zero-valued measurement. Covariance is updated using the numerically stable Joseph form.

## Repository layout

```text
src/lidar_perception/   filtering, clustering, tracking, I/O, and CLI modules
examples/               hardware-free and optional live examples
data/                   small recorded centroid sequence from the original project
tests/                  deterministic unit and integration tests
docs/images/            generated portfolio-ready results
```

## Live sensor use

The optional live example expects a module exposing a `YDLidarX2` class with the interface described
in `lidar_perception.hardware`:

```bash
python -m pip install -e '.[live]'
python examples/live_demo.py --port /dev/ttyUSB0 --driver-module ydlidar_x2
```

The driver from the earlier repository is not included because it had no explicit license. Install
a licensed compatible driver separately or supply your own adapter. See
[the project origins](docs/ORIGINS.md) for the migration and attribution notes.

## Current limitations

- Nearest-centroid selection tracks one object and does not perform multi-object association.
- DBSCAN parameters are fixed per run rather than adapted to range-dependent point density.
- Live behavior must be validated against the exact sensor driver and serial environment in use.
- The bundled motion demo is synthetic; `data/sample_track.json` is the included recorded dataset.

## Portfolio summary

Built a tested 2D LIDAR perception pipeline that filters sensor noise, detects objects with DBSCAN,
and tracks targets through missing measurements using a position-observed constant-velocity Kalman
filter. Refactored two experimental repositories into a documented Python package with offline and
live execution paths.

## License

MIT

