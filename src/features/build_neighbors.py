"""Generate directed zone neighbors from the TLC boundary archive."""

import csv
import io
import zipfile
from pathlib import Path

import shapefile
from shapely.geometry import shape

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "data/raw/tlc/taxi_zones.zip"
OUTPUT = ROOT / "data/zone_neighbors_v1.csv"
BOROUGHS = {"Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island"}


def main():
    with zipfile.ZipFile(ARCHIVE) as archive:
        parts = {ext: io.BytesIO(archive.read(f"taxi_zones/taxi_zones.{ext}"))
                 for ext in ("shp", "shx", "dbf")}
        reader = shapefile.Reader(**parts)
        zones = {}
        for item in reader.iterShapeRecords():
            record = item.record.as_dict()
            if record["borough"] in BOROUGHS:
                zones[int(record["LocationID"])] = shape(item.shape.__geo_interface__)
    invalid = [zone for zone, geometry in zones.items() if not geometry.is_valid]
    if invalid:
        raise ValueError(f"Invalid zone geometry: {invalid}")
    edges = []
    for zone, geometry in sorted(zones.items()):
        for other, neighbor in sorted(zones.items()):
            if zone != other and geometry.boundary.intersection(neighbor.boundary).length > 0:
                edges.append((zone, other))
    with OUTPUT.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("zone_id", "neighbor_zone_id"))
        writer.writerows(edges)
    print(f"{len(zones)} zones; {len(edges)} directed edges; no neighbors: "
          f"{sorted(set(zones) - {zone for zone, _ in edges})}")
    assert all((b, a) in edges and a != b for a, b in edges)


if __name__ == "__main__":
    main()
