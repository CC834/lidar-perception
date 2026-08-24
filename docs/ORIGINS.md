# Project origins

This repository consolidates and rewrites two earlier student prototypes:

- `CC834/LIDAR`: captured sensor and ultrasonic data, converted legacy text logs, applied
  distance/background filters, and plotted offline scans.
- `CC834/LidarFilter`: added live scan processing, DBSCAN clustering, several Kalman-filter
  experiments, dataset recording, and live visualization.

The new implementation retains those ideas and the small recorded centroid dataset while replacing
the duplicated lab scripts with tested modules and explicit configuration.

## Driver note

The old `ydlidar_x2.py` file identifies its author only as "SLW" and does not include a software
license. It is therefore not redistributed here. The optional live example accepts a separately
installed compatible driver through a narrow interface. This keeps the portfolio repository's MIT
license unambiguous.

