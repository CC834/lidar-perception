# Data

## Surface-material captures

`materials/` contains the original YDLIDAR X2 text captures used by the surface-response study:

```text
materials/<nominal-standoff>/<material>.txt
```

The three materials are cardboard, clothing, and glass. Each was recorded at nominal standoffs of
24, 50, and 100 cm. A file contains repeated front-facing sensor rotations with Cartesian position,
angle, and distance values. The analysis uses angle and distance, preserving the raw invalid-return
sentinel values so return rate can be measured.

The standoff names describe the original experimental arrangement. They are grouping variables for
cross-distance evaluation, not precision ground-truth range labels.

## Tracking capture

`sample_track.json` contains 11 recorded frames from the later object-tracking exploration. Each
frame stores a timestamp and two DBSCAN cluster centroids in millimetres. The tracking example
selects the centroid nearest to the sensor.
