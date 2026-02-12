"""
detect_las_clusters_v3.py

Cluster points and estimate cluster centers robustly + 1:1 matching.

Changes vs v2:
- Adds match_detections_1to1(): enforces 1:1 assignment (each detected center <=1 inventory point,
  each inventory point <=1 detected center), with max_distance cutoff.
- Can ignore duplicated inventory koord IDs (ambiguous) so they don't poison matching.
- Matching is performed in a 2D projected CRS (default EPSG:25832) to avoid compound CRS quirks.
- Keeps original detected geometry (incl. Z) in output; distance is computed in meters in work_crs.

Recommended:
- extract_cluster_centers(..., cluster_on="xy", eps ~ 1.0, min_samples=1)
- match_detections_1to1(..., work_crs="EPSG:25832", max_distance_m ~ 20..100, k_candidates 3..10)

"""

from __future__ import annotations

import numpy as np
import pandas as pd
import laspy
import geopandas as gpd

from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from shapely.geometry import Point
from typing import Optional, Tuple


# =============================================================================
# Geometry helpers
# =============================================================================

def _fit_plane_pca(P: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    P = np.asarray(P, dtype=float)
    if P.ndim != 2 or P.shape[1] != 3:
        raise ValueError("_fit_plane_pca expects Nx3 array")

    p0 = P.mean(axis=0)
    X = P - p0
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    n = Vt[-1]
    n = n / (np.linalg.norm(n) + 1e-12)

    a = np.array([1.0, 0.0, 0.0]) if abs(np.dot(n, [1, 0, 0])) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(n, a)
    e1 /= (np.linalg.norm(e1) + 1e-12)
    e2 = np.cross(n, e1)
    e2 /= (np.linalg.norm(e2) + 1e-12)
    return p0, n, e1, e2


def _project_to_plane(P: np.ndarray, p0: np.ndarray, e1: np.ndarray, e2: np.ndarray) -> np.ndarray:
    rel = P - p0
    return np.column_stack([rel @ e1, rel @ e2])


def _fit_circle_ls(uv: np.ndarray) -> Tuple[np.ndarray, float]:
    uv = np.asarray(uv, dtype=float)
    x, y = uv[:, 0], uv[:, 1]
    A = np.column_stack([x, y, np.ones_like(x)])
    b = -(x*x + y*y)
    Acoef, Bcoef, C = np.linalg.lstsq(A, b, rcond=None)[0]
    cx, cy = -Acoef / 2.0, -Bcoef / 2.0
    r2 = (Acoef*Acoef + Bcoef*Bcoef) / 4.0 - C
    r = float(np.sqrt(max(r2, 0.0)))
    return np.array([cx, cy], dtype=float), r


def _arc_coverage_deg(uv: np.ndarray, c: np.ndarray) -> float:
    uv = np.asarray(uv, dtype=float)
    if len(uv) < 3:
        return 0.0
    ang = np.arctan2(uv[:, 1] - c[1], uv[:, 0] - c[0])
    ang = np.sort(ang)
    gaps = np.diff(np.r_[ang, ang[0] + 2*np.pi])
    cov = 360.0 * (1.0 - gaps.max() / (2*np.pi))
    return float(max(0.0, min(360.0, cov)))


# =============================================================================
# Robust fixed-radius center fit (with guard rails)
# =============================================================================

def _fit_center_fixed_r_irls(
    uv: np.ndarray,
    r_fixed: float,
    c0: Optional[np.ndarray] = None,
    max_iter: int = 50,
    huber_k: float = 1.345,
    tol: float = 1e-9,
    step_max: Optional[float] = None,
) -> Tuple[np.ndarray, float, bool]:
    """
    Robust IRLS (Huber) for circle center with FIXED radius.

    Returns:
      center_2d, rms_radial_residual, ok_fit
    """
    uv = np.asarray(uv, dtype=float)
    if len(uv) < 3:
        c = uv.mean(axis=0)
        return c, np.nan, False

    c = uv.mean(axis=0) if c0 is None else np.array(c0, dtype=float)

    if step_max is None:
        step_max = max(0.05, 0.75 * float(r_fixed))

    ok_fit = True

    for _ in range(max_iter):
        dx = uv[:, 0] - c[0]
        dy = uv[:, 1] - c[1]
        di = np.sqrt(dx*dx + dy*dy) + 1e-12
        ri = di - r_fixed

        mad = np.median(np.abs(ri - np.median(ri))) + 1e-12
        s = 1.4826 * mad
        if s < 1e-12:
            s = np.std(ri) + 1e-12
        t = huber_k * s

        w = np.ones_like(ri)
        m = np.abs(ri) > t
        w[m] = t / (np.abs(ri[m]) + 1e-12)

        J = np.column_stack([-dx/di, -dy/di])  # (N,2)
        JT_W = (J.T * w)
        H = JT_W @ J
        g = JT_W @ ri

        try:
            delta = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            ok_fit = False
            break

        dn = float(np.linalg.norm(delta))
        if dn > step_max:
            delta = delta * (step_max / (dn + 1e-12))

        c_new = c + delta
        if not np.all(np.isfinite(c_new)):
            ok_fit = False
            break

        if np.linalg.norm(delta) < tol:
            c = c_new
            break

        c = c_new

    dx = uv[:, 0] - c[0]
    dy = uv[:, 1] - c[1]
    di = np.sqrt(dx*dx + dy*dy)
    rms = float(np.sqrt(np.mean((di - r_fixed)**2)))

    if not np.isfinite(rms):
        ok_fit = False

    return c, rms, ok_fit


def _compute_center_3d_fixed_radius(
    pts_xyz: np.ndarray,
    diameter_m: float
) -> Tuple[np.ndarray, float, float, float, bool]:
    """
    Plane -> 2D -> robust fixed-radius center -> back to 3D

    Returns:
      center3d, radius, rms, arc_deg, ok_fit
    """
    pts_xyz = np.asarray(pts_xyz, dtype=float)
    p0, n, e1, e2 = _fit_plane_pca(pts_xyz)
    uv = _project_to_plane(pts_xyz, p0, e1, e2)

    c_ls, _ = _fit_circle_ls(uv)
    r_fixed = float(diameter_m) / 2.0

    c2d, rms, ok_fit = _fit_center_fixed_r_irls(uv, r_fixed=r_fixed, c0=c_ls)
    arc = _arc_coverage_deg(uv, c2d)

    center3d = p0 + c2d[0]*e1 + c2d[1]*e2
    return center3d, r_fixed, float(rms), float(arc), bool(ok_fit)


# =============================================================================
# Utilities
# =============================================================================

def parse_diameter_to_m(s: Optional[str]) -> Optional[float]:
    """Accepts '150mm', '15cm', '0.15m', '0.15' (meters). Returns meters or None."""
    if s is None:
        return None
    t = str(s).strip().lower()
    if not t:
        return None
    if t.endswith("mm"):
        return float(t[:-2].strip()) / 1000.0
    if t.endswith("cm"):
        return float(t[:-2].strip()) / 100.0
    if t.endswith("m"):
        return float(t[:-1].strip())
    return float(t)


def _infer_driver(path: str) -> Optional[str]:
    p = path.lower()
    if p.endswith(".gpkg"):
        return "GPKG"
    if p.endswith(".shp"):
        return "ESRI Shapefile"
    return None


def _make_geometry(out_df: pd.DataFrame, output_path: str):
    """
    GPKG: store 3D geometry (PointZ)
    SHP/others: store 2D geometry (Point) and keep z as attribute
    """
    p = output_path.lower()
    if p.endswith(".gpkg"):
        return [Point(x, y, z) for x, y, z in zip(out_df.x, out_df.y, out_df.z)]
    else:
        return [Point(x, y) for x, y in zip(out_df.x, out_df.y)]


def _to_point(g):
    """Convert non-point geometries to a representative point so matching/distances work."""
    if g is None or g.is_empty:
        return None
    if g.geom_type == "Point":
        return g
    if g.geom_type in ("Polygon", "MultiPolygon"):
        return g.representative_point()
    return g.centroid


# =============================================================================
# Main API
# =============================================================================

def extract_cluster_centers(
    input_laz: str,
    output_path: str,
    eps: float = 1.0,
    min_samples: int = 1,
    z_offset: float = 0.0,
    diameter_m: Optional[float] = None,
    cluster_on: str = "xy",
    max_center_offset_m: Optional[float] = None,
) -> gpd.GeoDataFrame:
    """
    Always returns one output point per cluster.

    If diameter_m is provided:
      - n_pts >= 3: robust fixed-radius fit
      - n_pts == 2: mean (centroid)
      - n_pts == 1: single point

    Guard rail: if fit center jumps too far from cluster centroid in XY, fall back.
    """

    las = laspy.read(input_laz)
    x = np.asarray(las.x, dtype=float)
    y = np.asarray(las.y, dtype=float)
    z = np.asarray(las.z, dtype=float) - float(z_offset)
    coords_xyz = np.column_stack([x, y, z])

    cluster_on = cluster_on.lower().strip()
    if cluster_on == "xy":
        feat = np.column_stack([x, y])
    elif cluster_on == "xyz":
        feat = coords_xyz
    else:
        raise ValueError("cluster_on must be 'xy' or 'xyz'")

    clustering = DBSCAN(eps=float(eps), min_samples=int(min_samples)).fit(feat)
    labels = clustering.labels_.astype(int)

    mask = labels >= 0
    if not np.any(mask):
        raise RuntimeError("No clustered points found (all noise). Tune eps/min_samples.")

    coords_xyz = coords_xyz[mask]
    labels = labels[mask]

    df = pd.DataFrame(coords_xyz, columns=["px", "py", "pz"])
    df["cluster"] = labels

    if max_center_offset_m is None:
        max_center_offset_m = float(eps)

    rows = []
    r_fixed = None if diameter_m is None else float(diameter_m) / 2.0

    for cid, grp in df.groupby("cluster"):
        pts = grp[["px", "py", "pz"]].to_numpy(dtype=float)
        n_pts = int(len(pts))

        centroid = pts.mean(axis=0)

        method = ""
        ok_fit = True
        rms = np.nan
        arc = 0.0
        rad = np.nan

        if diameter_m is None:
            center = centroid
            method = "centroid(no_diameter)"
        else:
            rad = r_fixed

            if n_pts == 1:
                center = pts[0]
                method = "single_point"
            elif n_pts == 2:
                center = centroid
                method = "mean_2pts"
            else:
                center_fit, rad_fit, rms_fit, arc_fit, ok_fit = _compute_center_3d_fixed_radius(pts, float(diameter_m))
                center = center_fit
                rms = rms_fit
                arc = arc_fit
                rad = rad_fit
                method = "fixed_r_irls" if ok_fit else "fixed_r_irls_failed"

                if (not np.all(np.isfinite(center))) or (not ok_fit):
                    center = centroid
                    method = "fallback_centroid(fit_failed)"
                else:
                    off_xy = float(np.linalg.norm(center[:2] - centroid[:2]))
                    if not np.isfinite(off_xy) or off_xy > float(max_center_offset_m):
                        center = centroid
                        method = f"fallback_centroid(off_xy>{max_center_offset_m:g})"

        if diameter_m is None:
            err_bound = np.nan
        else:
            if method in ("single_point", "mean_2pts") or method.startswith("fallback_centroid"):
                err_bound = float(r_fixed)
            else:
                err_bound = float(rms) if np.isfinite(rms) else float(r_fixed)

        rows.append({
            "cluster": int(cid),
            "x": float(center[0]),
            "y": float(center[1]),
            "z": float(center[2]),
            "rad_m": float(rad) if np.isfinite(rad) else np.nan,
            "rms_m": float(rms) if np.isfinite(rms) else np.nan,
            "arc_deg": float(arc),
            "n_pts": int(n_pts),
            "method": method,
            "err_bound_m": float(err_bound) if np.isfinite(err_bound) else np.nan,
        })

    out_df = pd.DataFrame(rows).sort_values("cluster").reset_index(drop=True)
    geom = _make_geometry(out_df, output_path)

    try:
        crs = las.header.parse_crs()
    except Exception:
        crs = None

    gdf = gpd.GeoDataFrame(out_df, geometry=geom, crs=crs)

    driver = _infer_driver(output_path)
    if driver:
        gdf.to_file(output_path, driver=driver)
    else:
        gdf.to_file(output_path)

    print(f"✔ Wrote {len(gdf)} target centers → {output_path}")
    return gdf


def match_detections_1to1(
    detected_path: str,
    inventory_path: str,
    output_path: str,
    work_crs: str = "EPSG:25832",
    max_distance_m: float = 50.0,
    k_candidates: int = 5,
    ignore_duplicate_koord: bool = True,
) -> gpd.GeoDataFrame:
    """
    1:1 matching between detected centers and inventory points (inventory field 'koord').

    - Each detected point matches at most 1 inventory point
    - Each inventory point matches at most 1 detected point
    - Only considers candidates within max_distance_m
    - Optionally ignores duplicated inventory koord IDs (ambiguous)
    - Matching is computed in work_crs (2D meters); output keeps original detected geometry (incl. Z)

    Output columns:
      id        -> matched koord (string) or NA
      distance  -> match distance (meters) or NA
    """

    detected_gdf = gpd.read_file(detected_path)
    inventory_gdf = gpd.read_file(inventory_path)

    if detected_gdf.empty:
        raise RuntimeError(f"No features found in '{detected_path}'")
    if inventory_gdf.empty:
        raise RuntimeError(f"No features found in '{inventory_path}'")
    if "koord" not in inventory_gdf.columns:
        raise RuntimeError(f"Inventory layer '{inventory_path}' has no 'koord' field")
    if detected_gdf.crs is None or inventory_gdf.crs is None:
        raise RuntimeError("Both layers must have a CRS defined")

    # Ensure inventory is point geometry
    inventory_gdf = inventory_gdf.copy()
    inventory_gdf["geometry"] = inventory_gdf.geometry.apply(_to_point)
    inventory_gdf = inventory_gdf.dropna(subset=["geometry"])

    # Cast koord to str; optionally drop duplicates
    inventory_gdf["koord"] = inventory_gdf["koord"].astype(str)
    if ignore_duplicate_koord:
        dup = inventory_gdf.loc[inventory_gdf["koord"].duplicated(keep=False), "koord"].unique()
        if len(dup) > 0:
            print("⚠️ Ignoring duplicated inventory koord IDs:", list(dup))
            inventory_gdf = inventory_gdf[~inventory_gdf["koord"].isin(dup)].copy()

    if inventory_gdf.empty:
        raise RuntimeError("No inventory points left after filtering duplicates/invalid geometries.")

    # Work in 2D projected CRS for distances
    det2 = detected_gdf.to_crs(work_crs)
    inv2 = inventory_gdf.to_crs(work_crs)

    det_xy = np.column_stack([det2.geometry.x.to_numpy(), det2.geometry.y.to_numpy()])
    inv_xy = np.column_stack([inv2.geometry.x.to_numpy(), inv2.geometry.y.to_numpy()])

    if len(det2) == 0:
        raise RuntimeError("No detections to match.")
    if len(inv2) == 0:
        raise RuntimeError("No inventory points to match.")

    # Build candidate edges (k nearest inventory points per detection)
    k = int(min(k_candidates, len(inv2)))
    nn = NearestNeighbors(n_neighbors=k, algorithm="auto").fit(inv_xy)
    dists, idxs = nn.kneighbors(det_xy, return_distance=True)

    edges = []
    md = float(max_distance_m)
    for det_i in range(len(det2)):
        for j in range(k):
            dist = float(dists[det_i, j])
            if dist <= md:
                inv_j = int(idxs[det_i, j])
                edges.append((dist, det_i, inv_j))
    edges.sort(key=lambda t: t[0])

    # Greedy 1:1 assignment
    det_assigned = np.full(len(det2), -1, dtype=int)
    inv_used = np.zeros(len(inv2), dtype=bool)

    for dist, det_i, inv_j in edges:
        if det_assigned[det_i] != -1:
            continue
        if inv_used[inv_j]:
            continue
        det_assigned[det_i] = inv_j
        inv_used[inv_j] = True

    # Write match results back to original detected_gdf (keeps PointZ)
    out = detected_gdf.copy()
    out["id"] = None
    out["distance"] = np.nan

    inv_koord = inventory_gdf["koord"].astype(str).to_numpy()
    det_index = out.index.to_numpy()

    for det_i, inv_j in enumerate(det_assigned):
        if inv_j >= 0:
            out.loc[det_index[det_i], "id"] = inv_koord[inv_j]
            out.loc[det_index[det_i], "distance"] = float(
                np.hypot(det_xy[det_i, 0] - inv_xy[inv_j, 0], det_xy[det_i, 1] - inv_xy[inv_j, 1])
            )

    n_matched = int(np.sum(det_assigned >= 0))
    print(f"✔ 1:1 matched {n_matched} / {len(det2)} detections (max_distance={max_distance_m} m, k={k_candidates}).")
    print(f"  Unmatched detections: {len(det2) - n_matched}")
    print(f"  Unused inventory points: {int(np.sum(~inv_used))} / {len(inv2)}")

    driver = _infer_driver(output_path)
    if driver:
        out.to_file(output_path, driver=driver)
    else:
        out.to_file(output_path)

    print(f"✔ Written 1:1 matched layer → {output_path}")
    return out


# Optional: keep old many-to-one method (like v2) for debugging/comparison
def match_detections_nearest(
    detected_path: str,
    inventory_path: str,
    output_path: str,
    work_crs: str = "EPSG:25832",
    max_distance_m: Optional[float] = None,
) -> gpd.GeoDataFrame:
    """
    Many-to-one nearest join (like v2). Good for debugging, not for 1:1 evaluation.
    """
    detected_gdf = gpd.read_file(detected_path)
    inventory_gdf = gpd.read_file(inventory_path)

    if detected_gdf.empty:
        raise RuntimeError(f"No features found in '{detected_path}'")
    if inventory_gdf.empty:
        raise RuntimeError(f"No features found in '{inventory_path}'")
    if "koord" not in inventory_gdf.columns:
        raise RuntimeError(f"Inventory layer '{inventory_path}' has no 'koord' field")
    if detected_gdf.crs is None or inventory_gdf.crs is None:
        raise RuntimeError("Both layers must have a CRS defined")

    inventory_gdf = inventory_gdf.copy()
    inventory_gdf["geometry"] = inventory_gdf.geometry.apply(_to_point)
    inventory_gdf = inventory_gdf.dropna(subset=["geometry"])

    det2 = detected_gdf.to_crs(work_crs)
    inv2 = inventory_gdf.to_crs(work_crs)

    detected_matched = gpd.sjoin_nearest(
        det2,
        inv2[["koord", "geometry"]],
        how="left",
        distance_col="distance",
        max_distance=max_distance_m
    )
    detected_matched = detected_matched.rename(columns={"koord": "id"})
    if "index_right" in detected_matched.columns:
        detected_matched = detected_matched.drop(columns=["index_right"])

    # Copy id/distance back to original (keeps PointZ)
    out = detected_gdf.copy()
    out["id"] = detected_matched["id"].astype(object).to_numpy()
    out["distance"] = detected_matched["distance"].to_numpy()

    driver = _infer_driver(output_path)
    if driver:
        out.to_file(output_path, driver=driver)
    else:
        out.to_file(output_path)

    print(f"✔ Written nearest-join matched layer → {output_path}")
    return out


# =============================================================================
# Diagnostics: locate & explain unmatched clusters after 1:1 matching
# =============================================================================

def _geom_z(g) -> float:
    """Return Z if PointZ, else NaN."""
    if g is None or g.is_empty:
        return float("nan")
    try:
        c = g.coords[0]
        return float(c[2]) if len(c) >= 3 else float("nan")
    except Exception:
        return float("nan")


def get_unmatched_clusters(matched_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Return unmatched clusters (rows with id is NA/None) + x/y/z columns in the layer CRS.
    """
    if "id" not in matched_gdf.columns:
        raise RuntimeError("matched_gdf has no 'id' column. Did you run match_detections_1to1()?")

    un = matched_gdf[matched_gdf["id"].isna()].copy()
    if un.empty:
        # still return with x/y/z columns
        un["x"] = []
        un["y"] = []
        un["z"] = []
        return un

    un["x"] = un.geometry.x
    un["y"] = un.geometry.y
    un["z"] = un.geometry.apply(_geom_z)
    return un


def export_unmatched_clusters(
    unmatched_gdf: gpd.GeoDataFrame,
    out_gpkg: str,
    out_csv: Optional[str] = None,
) -> None:
    """
    Write unmatched clusters to GPKG (keeps geometry, incl. Z if present).
    Optionally also write a CSV (attributes + x/y/z).
    """
    driver = _infer_driver(out_gpkg)
    if driver:
        unmatched_gdf.to_file(out_gpkg, driver=driver)
    else:
        unmatched_gdf.to_file(out_gpkg)

    if out_csv:
        df = unmatched_gdf.copy()
        if "x" not in df.columns:
            df["x"] = df.geometry.x
            df["y"] = df.geometry.y
            df["z"] = df.geometry.apply(_geom_z)
        df.drop(columns="geometry").to_csv(out_csv, index=False)


def diagnose_unmatched_clusters(
    matched_path: str,
    inventory_path: str,
    work_crs: str = "EPSG:25832",
    max_distance_m: float = 50.0,
    k_candidates: int = 5,
    ignore_duplicate_koord: bool = True,
    out_gpkg: Optional[str] = None,
    out_diag_csv: Optional[str] = None,
    print_n: int = 50,
) -> Tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """
    Load matched output + inventory and:
      - extract unmatched clusters with coordinates
      - compute nearest inventory candidates in work_crs
      - explain why unmatched (too far / 1:1 conflict / duplicates excluded)

    Returns:
      unmatched_gdf (in original matched CRS) and diag_df (pandas DataFrame).
    """

    m = gpd.read_file(matched_path)
    inv = gpd.read_file(inventory_path)

    if m.empty:
        raise RuntimeError(f"Matched layer empty: {matched_path}")
    if inv.empty:
        raise RuntimeError(f"Inventory layer empty: {inventory_path}")
    if "koord" not in inv.columns:
        raise RuntimeError(f"Inventory layer has no 'koord' field: {inventory_path}")
    if m.crs is None or inv.crs is None:
        raise RuntimeError("Both matched layer and inventory must have CRS defined")

    # unmatched clusters (native CRS)
    un = get_unmatched_clusters(m)

    print(f"Unmatched clusters: {len(un)} / {len(m)}")
    if len(un) == 0:
        diag = pd.DataFrame(columns=[
            "cluster", "x_25832", "y_25832",
            "nearest_koord", "nearest_dist_m", "reason",
            "candidates_within_max", "free_candidates_within_max",
            "nearest_any_koord", "nearest_any_dist_m", "note"
        ])
        return un, diag

    # inventory: ensure points
    inv = inv.copy()
    inv["geometry"] = inv.geometry.apply(_to_point)
    inv = inv.dropna(subset=["geometry"])
    inv["koord"] = inv["koord"].astype(str)

    # duplicates
    dup_ids = set(inv.loc[inv["koord"].duplicated(keep=False), "koord"].unique())
    inv_ok = inv
    if ignore_duplicate_koord and dup_ids:
        inv_ok = inv[~inv["koord"].isin(dup_ids)].copy()
        print("⚠️ Duplicated koord excluded from matching:", list(dup_ids))

    if inv_ok.empty:
        raise RuntimeError("No inventory points left after excluding duplicates/invalid geometries.")

    # Work in 2D projected CRS for distances
    un2 = un.to_crs(work_crs)
    inv2_all = inv.to_crs(work_crs)
    inv2_ok = inv_ok.to_crs(work_crs)

    det_xy = np.column_stack([un2.geometry.x.to_numpy(), un2.geometry.y.to_numpy()])

    # Used inventory IDs already assigned in the matched output
    used_ids = set(m["id"].dropna().astype(str).unique())

    # Nearest neighbor search in filtered inventory (the one used for matching)
    inv_ok_xy = np.column_stack([inv2_ok.geometry.x.to_numpy(), inv2_ok.geometry.y.to_numpy()])
    k_ok = int(min(k_candidates, len(inv2_ok)))
    nn_ok = NearestNeighbors(n_neighbors=k_ok, algorithm="auto").fit(inv_ok_xy)
    d_ok, i_ok = nn_ok.kneighbors(det_xy, return_distance=True)

    # Also compute the absolute nearest in full inventory (incl duplicates)
    inv_all_xy = np.column_stack([inv2_all.geometry.x.to_numpy(), inv2_all.geometry.y.to_numpy()])
    nn_any = NearestNeighbors(n_neighbors=1, algorithm="auto").fit(inv_all_xy)
    d_any, i_any = nn_any.kneighbors(det_xy, return_distance=True)

    inv_ok_koord = inv2_ok["koord"].to_numpy()
    inv_all_koord = inv2_all["koord"].to_numpy()

    md = float(max_distance_m)
    diag_rows = []

    # choose cluster label column if exists
    cluster_col = "cluster" if "cluster" in un.columns else None

    for row_i in range(len(un2)):
        # candidates (filtered inventory)
        cand_idx = i_ok[row_i]
        cand_dist = d_ok[row_i]
        cand_ids = inv_ok_koord[cand_idx]

        within = [(str(cid), float(cd)) for cid, cd in zip(cand_ids, cand_dist) if float(cd) <= md]
        free = [(cid, cd) for cid, cd in within if cid not in used_ids]

        # nearest in ANY inventory (including duplicates)
        nearest_any_id = str(inv_all_koord[int(i_any[row_i, 0])])
        nearest_any_dist = float(d_any[row_i, 0])

        # decide reason
        note = ""
        if len(within) == 0:
            # maybe excluded duplicate would have been close?
            if (nearest_any_id in dup_ids) and (nearest_any_dist <= md) and ignore_duplicate_koord:
                reason = "Closest inventory koord is duplicated and was excluded"
                note = f"closest_duplicated={nearest_any_id}"
            else:
                reason = "No inventory candidate within max_distance_m"
        else:
            if len(free) > 0:
                # This should be rare: indicates it *could* have matched but didn’t.
                # Usually implies k_candidates too small during matching OR different inventory preprocessing.
                reason = "Has free candidate within threshold (increase k_candidates or check preprocessing)"
            else:
                reason = "1:1 conflict (all candidates within threshold already assigned)"

        diag_rows.append({
            "cluster": int(un.iloc[row_i][cluster_col]) if cluster_col else int(un.index[row_i]),
            "x_native": float(un.iloc[row_i].get("x", un.geometry.x.iloc[row_i])),
            "y_native": float(un.iloc[row_i].get("y", un.geometry.y.iloc[row_i])),
            "z_native": float(un.iloc[row_i].get("z", _geom_z(un.geometry.iloc[row_i]))),
            "x_25832": float(det_xy[row_i, 0]),
            "y_25832": float(det_xy[row_i, 1]),
            "nearest_koord": str(within[0][0]) if within else str(cand_ids[0]),
            "nearest_dist_m": float(within[0][1]) if within else float(cand_dist[0]),
            "reason": reason,
            "candidates_within_max": "; ".join([f"{cid}:{cd:.2f}" for cid, cd in within[:10]]),
            "free_candidates_within_max": "; ".join([f"{cid}:{cd:.2f}" for cid, cd in free[:10]]),
            "nearest_any_koord": nearest_any_id,
            "nearest_any_dist_m": nearest_any_dist,
            "note": note,
        })

    diag = pd.DataFrame(diag_rows).sort_values("nearest_dist_m")

    print("\n--- Unmatched cluster coordinates (native CRS) ---")
    show_cols = [c for c in ["cluster", "x_native", "y_native", "z_native", "reason", "nearest_dist_m"] if c in diag.columns]
    print(diag[show_cols].head(print_n).to_string(index=False))

    print("\n--- Unmatched diagnostics (work_crs) ---")
    show_cols2 = [c for c in ["cluster", "x_25832", "y_25832", "nearest_koord", "nearest_dist_m", "reason", "note"] if c in diag.columns]
    print(diag[show_cols2].head(print_n).to_string(index=False))

    # exports
    if out_gpkg:
        export_unmatched_clusters(un, out_gpkg, None)
        print("\nWrote unmatched clusters:", out_gpkg)

    if out_diag_csv:
        diag.to_csv(out_diag_csv, index=False)
        print("Wrote unmatched diagnostics:", out_diag_csv)

    return un, diag

