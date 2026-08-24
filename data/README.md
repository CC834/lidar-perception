# Data

`sample_track.json` contains 11 recorded frames migrated from the original `LidarFilter` project.
Each frame stores a timestamp and the centroids of two DBSCAN clusters in millimetres. The CLI
selects the centroid nearest to the sensor for the single-target tracking example.

Large raw captures are intentionally excluded from this portfolio repository. The point-cloud
reader still accepts the earlier JSON and text-log formats, so archived experiments can be replayed
without committing them here.

