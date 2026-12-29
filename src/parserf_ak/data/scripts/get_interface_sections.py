"""Build the derived interface section GeoJSON file from the raw features.

Reads the 42 files in RawData/nshm-alaska-3.1-maint/subduction/interface/features/*.geojson and
writes DerivedData/nshm-alaska-3.1-maint/interface_sections.geojson, with the 14 sections of each
structure sorted by id: narrow (4820-4833), wide (4840-4853), and geodetic (4860-4873).

Each feature has the section id, the raw 3D MultiLineString, and the properties name, name2,
deformation_model, seismogenic_zone, upper_depth_km, and lower_depth_km. name is the
section only, "Adak". name2 follows the rupture-set names in interface_ruptures.csv, e.g.
"Adak (geologic, narrow)" and "Adak (geodetic)". The raw names are "Adak (narrow)" and
"Adak (geodetic)".

Notes
-----
- Each raw feature is a MultiLineString of two traces: the upper (updip) edge and the lower
  (downdip) edge, with vertices [lon, lat, depth_km] and depth positive down. The geometry is
  copied as is, with no reordering.
- upper_depth_km and lower_depth_km are the vertex depths of the two traces. Where the depth varies
  along a trace the value is null; no maximum or mean is substituted.
- seismogenic_zone is narrow, wide or, for geodetic, "modeled" (the zones come from geodetic
  inversions).
- No dip or width is computed; the two traces have different numbers of vertices.
- The raw state and stroke properties are dropped.

Usage
-----
Can be run from any directory:
    uv run python src/parserf_ak/data/scripts/get_interface_sections.py

Examples
--------
From the project root:
    uv run python src/parserf_ak/data/scripts/get_interface_sections.py

From the data directory:
    cd src/parserf_ak/data && uv run python scripts/get_interface_sections.py
"""

import json
import re
from pathlib import Path

MODEL = "nshm-alaska-3.1-maint"

# First section id of each structure; each has N_SECTIONS consecutive ids.
FIRST_ID = {"narrow": 4820, "wide": 4840, "geodetic": 4860}
N_SECTIONS = 14
NAME_PATTERN = re.compile(r"^(?P<section>.+) \((?P<structure>narrow|wide|geodetic)\)$")
# Output name2 suffix, as in the rupture-set names of interface_ruptures.csv.
OUTPUT_SUFFIX = {
    "narrow": "(geologic, narrow)",
    "wide": "(geologic, wide)",
    "geodetic": "(geodetic)",
}
# (deformation_model, seismogenic_zone) of each structure.
MODEL_AND_ZONE = {
    "narrow": ("geologic", "narrow"),
    "wide": ("geologic", "wide"),
    "geodetic": ("geodetic", "modeled"),
}


def read_features(feature_dir: Path) -> list[dict]:
    """Return the validated raw feature of each section file, sorted by id."""
    features = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(feature_dir.glob("*.geojson"))
    ]
    for feature in features:
        name = feature["properties"]["name"]
        geometry = feature["geometry"]
        if feature["type"] != "Feature" or geometry["type"] != "MultiLineString":
            raise ValueError(f"{name}: expected a Feature with a MultiLineString")
        if len(geometry["coordinates"]) != 2:
            raise ValueError(f"{name}: expected 2 traces, got {len(geometry['coordinates'])}")
        if any(len(vertex) != 3 for trace in geometry["coordinates"] for vertex in trace):
            raise ValueError(f"{name}: expected [lon, lat, depth] vertices")
        if not NAME_PATTERN.match(name):
            raise ValueError(f"{name}: name does not end with (narrow), (wide) or (geodetic)")
    ids = [feature["id"] for feature in features]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate section ids")
    return sorted(features, key=lambda feature: feature["id"])


def split_by_structure(features: list[dict]) -> dict[str, list[dict]]:
    """Return the features of each structure after checking ids and names against the pattern."""
    by_structure = {structure: [] for structure in FIRST_ID}
    for feature in features:
        structure = NAME_PATTERN.match(feature["properties"]["name"])["structure"]
        by_structure[structure].append(feature)

    for structure, group in by_structure.items():
        expected = list(range(FIRST_ID[structure], FIRST_ID[structure] + N_SECTIONS))
        if [feature["id"] for feature in group] != expected:
            raise ValueError(f"{structure}: ids do not match {expected[0]}-{expected[-1]}")

    # The same section has the same offset from the first id in every structure.
    sections = [
        {
            NAME_PATTERN.match(group[i]["properties"]["name"])["section"]
            for group in by_structure.values()
        }
        for i in range(N_SECTIONS)
    ]
    if any(len(names) != 1 for names in sections):
        raise ValueError("A section has a different name in the narrow, wide and geodetic files")
    return by_structure


def dumps_readable(collection: dict) -> str:
    """Return indented JSON with each coordinate array on a single line."""
    text = json.dumps(collection, indent=2)
    return re.sub(
        r"\[\s*(-?[\d.eE+-]+(?:,\s*-?[\d.eE+-]+)+)\s*\]",
        lambda m: "[" + re.sub(r"\s+", " ", m[1]) + "]",
        text,
    )


def edge_depth(trace: list[list[float]]) -> float | None:
    """Return the depth shared by all vertices of a trace, or None if it varies."""
    depths = {vertex[2] for vertex in trace}
    return depths.pop() if len(depths) == 1 else None


def section_feature(feature: dict) -> dict:
    """Return the output feature of a section: id, raw geometry, and properties."""
    match = NAME_PATTERN.match(feature["properties"]["name"])
    deformation_model, seismogenic_zone = MODEL_AND_ZONE[match["structure"]]
    upper, lower = feature["geometry"]["coordinates"]
    return {
        "type": "Feature",
        "id": feature["id"],
        "geometry": feature["geometry"],
        "properties": {
            "name": match["section"],
            "name2": f"{match['section']} {OUTPUT_SUFFIX[match['structure']]}",
            "deformation_model": deformation_model,
            "seismogenic_zone": seismogenic_zone,
            "upper_depth_km": edge_depth(upper),
            "lower_depth_km": edge_depth(lower),
        },
    }


def write_geojson(features: list[dict], path: Path) -> None:
    """Write the sections as a FeatureCollection."""
    collection = {
        "type": "FeatureCollection",
        "features": [section_feature(feature) for feature in features],
    }
    path.write_text(dumps_readable(collection), encoding="utf-8")


def main() -> None:
    """Write the derived interface section file for the model."""
    data_dir = Path(__file__).resolve().parent.parent
    feature_dir = data_dir / "RawData" / MODEL / "subduction" / "interface" / "features"
    out_dir = data_dir / "DerivedData" / MODEL
    print(f"Processing {feature_dir}")

    features = read_features(feature_dir)
    split_by_structure(features)  # checks ids and names
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "interface_sections.geojson"
    write_geojson(features=features, path=path)
    print(f"✅ Saved {len(features)} features to {path}")


if __name__ == "__main__":
    main()
