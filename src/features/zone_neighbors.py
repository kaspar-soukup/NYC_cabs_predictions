"""Zone adjacency from the TLC taxi_zones shapefile.

Two zones are neighbours if their polygons touch, allowing a 200 ft tolerance
for digitising slivers and narrow streets between boundaries. Zones separated
by water (e.g. Manhattan and Brooklyn) are not neighbours: riders cannot walk
across a river to a nearby pickup. Zones with no land neighbour (islands such
as Governors Island or Rikers) get their 3 nearest zones by centroid distance.

Run from the repository root to print a summary:

    python -m src.features.zone_neighbors
"""
from pathlib import Path

import numpy as np
import pandas as pd
import shapefile
from shapely.geometry import shape
from shapely.strtree import STRtree

ROOT = Path(__file__).resolve().parents[2]
CANDIDATES = [ROOT / "taxi_zones/taxi_zones.shp", ROOT / "data/raw/tlc/taxi_zones/taxi_zones.shp",
              ROOT / "data/raw/taxi_zones/taxi_zones.shp"]
TOLERANCE_FT = 200
FALLBACK_K = 3


def shapefile_path():
    for path in CANDIDATES:
        if path.exists():
            return path
    raise FileNotFoundError(f"taxi_zones.shp not found in any of {[str(p) for p in CANDIDATES]}")


def neighbors():
    """Return a DataFrame of (zone_id, neighbor_id, rule) pairs."""
    reader = shapefile.Reader(str(shapefile_path()))
    geoms = {}
    for sr in reader.iterShapeRecords():
        zone = int(sr.record["LocationID"])
        geom = shape(sr.shape.__geo_interface__).buffer(0)  # repair invalid rings
        geoms[zone] = geoms[zone].union(geom) if zone in geoms else geom
    ids = sorted(geoms)
    polys = [geoms[z] for z in ids]
    tree = STRtree(polys)
    pairs = []
    for i, zone in enumerate(ids):
        for j in tree.query(polys[i].buffer(TOLERANCE_FT)):
            if j != i and polys[i].distance(polys[j]) <= TOLERANCE_FT:
                pairs.append((zone, ids[j], "touch"))
    found = {z for z, _, _ in pairs}
    centroids = np.array([[p.centroid.x, p.centroid.y] for p in polys])
    for i, zone in enumerate(ids):
        if zone not in found:
            dist = np.hypot(*(centroids - centroids[i]).T)
            dist[i] = np.inf
            pairs += [(zone, ids[j], "nearest") for j in np.argsort(dist)[:FALLBACK_K]]
    return pd.DataFrame(pairs, columns=["zone_id", "neighbor_id", "rule"])


def adjacency_matrix(zone_ids):
    """Row-normalised neighbour matrix aligned with zone_ids (neighbour mean)."""
    pairs = neighbors()
    index = {z: k for k, z in enumerate(zone_ids)}
    A = np.zeros((len(zone_ids), len(zone_ids)))
    for z, n in zip(pairs.zone_id, pairs.neighbor_id):
        if z in index and n in index:
            A[index[z], index[n]] = 1.0
    # A zone whose only neighbours are absent from the data falls back to the city mean.
    empty = A.sum(1) == 0
    A[empty] = 1.0
    A[empty, np.flatnonzero(empty)] = 0.0
    return A / A.sum(1, keepdims=True)


if __name__ == "__main__":
    p = neighbors()
    counts = p.groupby("zone_id").size()
    print(f"{p.zone_id.nunique()} zones, {len(p)} directed pairs; neighbours per zone: "
          f"median {counts.median():.0f}, min {counts.min()}, max {counts.max()}")
    print("fallback (no land neighbour):", sorted(p.loc[p.rule == "nearest", "zone_id"].unique()))
