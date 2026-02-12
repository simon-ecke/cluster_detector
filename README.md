# LiDAR Cluster Detector

A Python toolkit for detecting and localizing point clusters in LiDAR point clouds, with robust center estimation and 1:1 matching to ground-truth inventory data.

## Overview

This repository provides algorithms for:

1. **Cluster Detection**: DBSCAN-based clustering of point returns in LAS/LAZ point clouds
2. **Robust Center Estimation**: Accurate cluster center localization with configurable parameters
3. **1:1 Matching**: Optimal assignment between detected cluster centers and inventory reference points with distance constraints
4. **Diagnostic Tools**: Visualization and analysis of matching results, including error roses and ECDF plots

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Basic Workflow

```python
from modules.detect_las_clusters_v3 import extract_cluster_centers, match_detections_1to1
from modules.visualizations import compute_offsets, plot_ecdf

# 1. Extract cluster centers from LAS file
gdf_centers = extract_cluster_centers(
    input_laz="path/to/pointcloud.las",
    output_path="detected_centers.gpkg",
    eps=1.0,                    # DBSCAN epsilon (m)
    min_samples=1,              # DBSCAN min_samples
    z_offset=0.5,               # Vertical offset correction (m)
    diameter_m=0.6,             # Known target diameter (m)
    cluster_on="xy",            # Cluster in 2D (xy) or 3D (xyz)
    max_center_offset_m=1.0     # Guard rail for fit offset
)

# 2. Match to inventory (1:1 assignment)
gdf_matched = match_detections_1to1(
    detected_path="detected_centers.gpkg",
    inventory_path="inventory.shp",
    output_path="matched_output.gpkg",
    work_crs="EPSG:25832",      # Projected CRS for distance computation
    max_distance_m=50.0,        # Maximum matching distance
    k_candidates=5,             # k-NN candidates per detection
    ignore_duplicate_koord=True # Skip ambiguous inventory IDs
)
```

### Visualization

```python
from modules.visualizations import compute_offsets, plot_ecdf, rose_distance_height_count_color

# Compute error vectors
dx, dy, dist, bearing = compute_offsets(x_gps, y_gps, x_lidar, y_lidar)

# Plot ECDF of horizontal errors
plot_ecdf(dist, title="ECDF of horizontal error")

# Error rose diagram (bearing vs. distance)
rose_distance_height_count_color(
    bearing_deg=bearing,
    distances=dist,
    bins=24,          # 15° bins
    stat="median",    # Bar height = median distance
    title="Error rose"
)
```

## API Reference

### `extract_cluster_centers()`

Clusters point cloud returns and estimates cluster centers.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `input_laz` | str | - | Path to input LAS/LAZ file |
| `output_path` | str | - | Output path (.gpkg or .shp) |
| `eps` | float | 1.0 | DBSCAN neighborhood radius (m) |
| `min_samples` | int | 1 | DBSCAN minimum cluster size |
| `z_offset` | float | 0.0 | Vertical offset subtracted from Z |
| `diameter_m` | float | None | Known target diameter (m) |
| `cluster_on` | str | "xy" | Cluster dimensions ("xy" or "xyz") |
| `max_center_offset_m` | float | eps | Maximum center offset from centroid |

**Returns**: GeoDataFrame with columns: `cluster`, `x`, `y`, `z`, `rad_m`, `rms_m`, `arc_deg`, `n_pts`, `method`, `err_bound_m`

### `match_detections_1to1()`

Performs 1:1 assignment between detections and inventory.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `detected_path` | str | - | Path to detected centers |
| `inventory_path` | str | - | Path to inventory (must have 'koord' field) |
| `output_path` | str | - | Output path for matched layer |
| `work_crs` | str | "EPSG:25832" | Projected CRS for distance calculation |
| `max_distance_m` | float | 50.0 | Maximum matching distance |
| `k_candidates` | int | 5 | k-NN candidates per detection |
| `ignore_duplicate_koord` | bool | True | Exclude duplicate inventory IDs |

**Returns**: GeoDataFrame with added columns: `id` (matched koord), `distance` (m)

### `diagnose_unmatched_clusters()`

Analyzes and exports unmatched detections with diagnostic information.

## Output Formats

- **GPKG**: Full 3D geometry (PointZ) preserved
- **Shapefile**: 2D geometry with Z as attribute column

## Dependencies

- numpy
- pandas
- geopandas
- laspy
- scikit-learn
- shapely
- matplotlib

## File Structure

```
cluster_detector/
├── cluster_detector_v3.ipynb    # Interactive workflow notebook
├── modules/
│   ├── detect_las_clusters_v3.py  # Core algorithms
│   └── visualizations.py          # Plotting utilities
├── requirements.txt
└── README.md
```

## Citation

If you use this software in your research, please cite:

```bibtex
@software{lidar_cluster_detector,
  title = {LiDAR Cluster Detector},
  year = {2026},
  url = {https://github.com/simon-ecke/cluster_detector}
}
```

## License

MIT License

## Contributing

Contributions are welcome! Please open an issue or submit a pull request.
