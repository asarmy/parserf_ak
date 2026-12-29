"""Build the derived crustal zone (gridded seismicity) tables from the raw zone files.

Reads the 5 zones in RawData/nshm-alaska-3.1-maint/active-crust/zone/ (one .geojson and one .csv
each) and writes, into DerivedData/nshm-alaska-3.1-maint/:
- zones_crustal.geojson: id, name, strike, style, and polygon of each zone
- zones_crustal_gr.csv: Gutenberg-Richter MFD parameters, one row per zone
- zones_crustal_nodes.csv: grid nodes with pow10_a and a, one row per node

Notes
-----
- pow10_a is the USGS csv column named "rate". It is 10^a, NOT a yearly rate of M6.5-7.9
  earthquakes.
- The incremental yearly rate in each dm-wide magnitude bin is pow10_a * 10^(-b*M).
- a = log10(pow10_a), rounded to 7 decimals.
- The a of 0.0 in the raw geojson mfd-tree is a placeholder that is not used.

Usage
-----
Can be run from any directory:
    uv run python src/parserf_ak/data/scripts/get_crustal_zones.py

Examples
--------
From the project root:
    uv run python src/parserf_ak/data/scripts/get_crustal_zones.py

From the data directory:
    cd src/parserf_ak/data && uv run python scripts/get_crustal_zones.py
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

MODEL = "nshm-alaska-3.1-maint"

# Focal mechanism style by zone id, from the USGS zone-config.json files (not copied into RawData).
STYLE = {
    4600: "STRIKE_SLIP",  # Coast Shear Zone
    4601: "REVERSE",  # Pamplona
    4602: "REVERSE",  # Cook Inlet
    4603: "REVERSE",  # Kodiak Shelf
    4604: "REVERSE",  # Northern Alaska Range
}
A_DECIMALS = 7


def read_features(zone_dir: Path) -> list[dict]:
    """Return the raw feature of each zone file, sorted by id."""
    features = [
        json.loads(path.read_text(encoding="utf-8")) for path in sorted(zone_dir.glob("*.geojson"))
    ]
    return sorted(features, key=lambda feature: feature["id"])


def check_features(features: list[dict], zone_dir: Path) -> None:
    """Raise ValueError unless ids, styles, csv files, and geometries are consistent."""
    ids = [feature["id"] for feature in features]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate zone ids: {ids}")
    mismatched = sorted(set(ids) ^ set(STYLE))
    if mismatched:
        raise ValueError(f"Zone ids without a style, or styles without a zone file: {mismatched}")

    used = {feature["properties"]["rate"] for feature in features}
    present = {path.name for path in zone_dir.glob("*.csv")}
    if used != present:
        raise ValueError(
            f"Missing csv files: {sorted(used - present)}; unused: {sorted(present - used)}"
        )

    not_polygons = [f["id"] for f in features if f["geometry"]["type"] != "Polygon"]
    if not_polygons:
        raise ValueError(f"Zone geometry is not a Polygon: {not_polygons}")


def gr_branch(feature: dict) -> dict:
    """Return the values of the single GR branch in the zone's mfd-tree."""
    tree = feature["properties"]["mfd-tree"]
    if len(tree) != 1 or tree[0]["value"]["type"] != "GR":
        raise ValueError(f"Zone {feature['id']} does not have exactly one GR branch")
    return tree[0]["value"]


def gr_table(features: list[dict]) -> pd.DataFrame:
    """Return the Gutenberg-Richter parameters, one row per zone."""
    records = []
    for feature in features:
        branch = gr_branch(feature)
        records.append(
            {
                "id": feature["id"],
                "name": feature["properties"]["name"],
                "b": branch["b"],
                "mmin": branch["mMin"],
                "mmax": branch["mMax"],
                "dm": branch["Δm"],
            }
        )
    return pd.DataFrame(records)


def zone_nodes(feature: dict, csv_path: Path) -> pd.DataFrame:
    """Return the grid nodes of one zone, in raw csv order."""
    # Read rate as text so that every digit is written back unchanged.
    raw = pd.read_csv(csv_path, dtype={"rate": str})
    values = raw["rate"].astype(float)
    if not (values > 0).all():
        raise ValueError(f"Missing or non-positive rate in {csv_path}")
    if raw.duplicated(["lon", "lat"]).any():
        raise ValueError(f"Duplicate nodes in {csv_path}")
    return pd.DataFrame(
        {
            "id": feature["id"],
            "name": feature["properties"]["name"],
            "lon": raw["lon"],
            "lat": raw["lat"],
            "pow10_a": raw["rate"],
            "a": np.log10(values).round(A_DECIMALS),
        }
    )


def nodes_table(features: list[dict], zone_dir: Path) -> pd.DataFrame:
    """Return the grid nodes of all zones, one row per node."""
    return pd.concat(
        [
            zone_nodes(feature, csv_path=zone_dir / feature["properties"]["rate"])
            for feature in features
        ],
        ignore_index=True,
    )


def dumps_readable(collection: dict) -> str:
    """Return indented JSON with each coordinate array on a single line."""
    text = json.dumps(collection, indent=2)
    return re.sub(
        r"\[\s*(-?[\d.eE+-]+(?:,\s*-?[\d.eE+-]+)+)\s*\]",
        lambda m: "[" + re.sub(r"\s+", " ", m[1]) + "]",
        text,
    )


def write_geojson(features: list[dict], path: Path) -> None:
    """Write id, name, strike, style, and the unchanged raw polygon of each zone."""
    collection = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": feature["id"],
                "geometry": feature["geometry"],
                "properties": {
                    "name": feature["properties"]["name"],
                    "strike": feature["properties"]["strike"],
                    "style": STYLE[feature["id"]],
                },
            }
            for feature in features
        ],
    }
    path.write_text(dumps_readable(collection), encoding="utf-8")


def main() -> None:
    """Write the three derived crustal zone files for the model."""
    data_dir = Path(__file__).resolve().parent.parent
    zone_dir = data_dir / "RawData" / MODEL / "active-crust" / "zone"
    out_dir = data_dir / "DerivedData" / MODEL
    print(f"Processing {zone_dir}")

    features = read_features(zone_dir)
    check_features(features, zone_dir=zone_dir)
    tables = {
        "zones_crustal_gr.csv": gr_table(features),
        "zones_crustal_nodes.csv": nodes_table(features, zone_dir=zone_dir),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out_dir / name, index=False)
        print(f"✅ Saved {len(table)} records to {out_dir / name}")
    write_geojson(features, out_dir / "zones_crustal.geojson")
    print(f"✅ Saved {len(features)} features to {out_dir / 'zones_crustal.geojson'}")


if __name__ == "__main__":
    main()
