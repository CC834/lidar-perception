# Project origins

This repository consolidates and rewrites two earlier stages of my sensor exploration:

- `CC834/LIDAR`: investigated how cardboard, clothing, and glass affected sensor returns, captured
  LIDAR and ultrasonic data, converted text logs, and plotted offline scans.
- `CC834/LidarFilter`: added live scan processing, DBSCAN clustering, several Kalman-filter
  experiments, dataset recording, and live visualization.

The new implementation retains the real material captures and recorded centroid dataset while
replacing the exploratory scripts with tested modules, explicit configuration, and grouped
evaluation.

## Driver note

The old `ydlidar_x2.py` file identifies its author only as "SLW" and does not include a software
license. It is therefore not redistributed here. The optional live example accepts a separately
installed compatible driver through a narrow interface. This keeps the portfolio repository's MIT
license unambiguous.
