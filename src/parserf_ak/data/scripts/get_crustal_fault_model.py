"""Build the derived crustal single-fault tables from the raw fault GeoJSON files.

Reads the 77 files in RawData/nshm-alaska-3.1-maint/active-crust/fault/*.geojson and writes, into
DerivedData/nshm-alaska-3.1-maint/:
- faults_crustal_data.csv: geometry and slip rates, one row per fault
- faults_crustal_gr.csv: Gutenberg-Richter ("partial-rupture") MFD parameters and weights, one row
  per fault and magnitude branch (mag_id: low, pref, high)
- faults_crustal_characteristic.csv: characteristic ("single-rupture") MFD parameters and weights,
  one row per fault and magnitude branch
- faults_crustal.geojson: id, name, and trace of each fault

The nshmp-lib model's mfd-map.json, mfd-config.json, and rate-tree.json are not read; the values
they would supply are instead in the constants below.

- Slip rate is a property of the fault and is stored only in faults_crustal_data.csv. The MFD
  files have no deformation_model column because their parameters are the same in both deformation
  models.
- wt_mfd is the weight of the GR or characteristic MFD, and wt_mag that of the magnitude branch.
- The GR and characteristic branches follow nshmp-lib 1.7.22 (FaultRuptureSet.updateGr and
  hasEpistemic). For a fault with mag <= MMIN the engine replaces the PARTIAL branch with SINGLE at
  the fault magnitude, so both branches are characteristic: the fault has no rows in the GR file
  and wt_mfd = 1.0 in the characteristic file (11 faults).
- The epistemic magnitudes (mag -/+ MAG_UNC) apply to every SINGLE branch, so they stay valid for
  the characteristic branch even where mag - MAG_UNC < MMIN. The GR branch uses them only where
  mag - DM/2 - MAG_UNC > MMIN. For MMIN < mag <= 6.65 the GR branch is kept at WT_GR with the pref
  magnitude only, at wt_mag = 1.0 (4 faults, including Chedotlothna).
- GR mmax is the magnitude of the branch.

Gotchas
-------
- slip_rate_mm_yr_geodetic equals the geologic rate for 57 faults, because faults without a
   geodetic rate get their geologic rate in both columns. Only 6 faults have a different nonzero
   geodetic rate, and 14 are exactly 0.

Usage
-----
Can be run from any directory:
    uv run python src/parserf_ak/data/scripts/get_crustal_fault_model.py

Examples
--------
From the project root:
    uv run python src/parserf_ak/data/scripts/get_crustal_fault_model.py

From the data directory:
    cd src/parserf_ak/data && uv run python scripts/get_crustal_fault_model.py
"""

import json
import re
from pathlib import Path

import pandas as pd

MODEL = "nshm-alaska-3.1-maint"

# Values the model keeps in mfd-map.json, mfd-config.json, and rate-tree.json.
MMIN = 6.5
B_VALUE = 0.82
DM = 0.1
WT_GR = 0.5
WT_CHAR = 0.5
SIG_M = 0.12
N_SIG = 2
MAG_UNC = 0.1
MAG_WT_PREF, MAG_WT_LOW, MAG_WT_HIGH = 0.3334, 0.3333, 0.3333
RND = 2


def read_features(fault_dir: Path) -> list[dict]:
    """Return the raw feature of each fault file, sorted by id."""
    features = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(fault_dir.glob("*.geojson"))
    ]
    return sorted(features, key=lambda feature: feature["id"])


def data_table(features: list[dict]) -> pd.DataFrame:
    """Return geometry and slip rates, one row per fault."""
    records = []
    for feature in features:
        props = feature["properties"]
        records.append(
            {
                "id": feature["id"],
                "name": props["name"],
                "dip": props["dip"],
                "rake": props["rake"],
                "upper_depth_km": props["upper-depth"],
                "lower_depth_km": props["lower-depth"],
                "length_km": float(props["length"]),
                "slip_rate_mm_yr_geodetic": props["rate-map"]["ELLIOT"]["rate"],
                "slip_rate_mm_yr_geologic": props["rate-map"]["GEO"]["rate"],
            }
        )
    return pd.DataFrame(records)


def magnitude_branches(feature: dict) -> list[dict]:
    """Return id, name, and magnitude of each epistemic magnitude branch of a fault."""
    props = feature["properties"]
    # Three raw magnitudes are JSON numbers and the rest are strings; float() takes both.
    mag = float(props["magnitude"])
    return [
        {"id": feature["id"], "name": props["name"], "mag_id": mag_id, "mag": value, "wt_mag": wt}
        for mag_id, value, wt in (
            ("low", round(mag - MAG_UNC, RND), MAG_WT_LOW),
            ("pref", mag, MAG_WT_PREF),
            ("high", round(mag + MAG_UNC, RND), MAG_WT_HIGH),
        )
    ]


def has_gr(mag: float) -> bool:
    """Return whether a fault of this magnitude has a GR branch."""
    return mag > MMIN


def gr_table(features: list[dict]) -> pd.DataFrame:
    """Return the Gutenberg-Richter rows; none where the fault has no GR branch."""
    records = []
    for feature in features:
        low, pref, high = magnitude_branches(feature)
        if not has_gr(pref["mag"]):
            continue
        # GR epistemic branches are dropped when the lowest one would not reach above MMIN.
        if round(pref["mag"] - DM / 2 - MAG_UNC, 6) > MMIN:
            branches = [low, pref, high]
        else:
            branches = [{**pref, "wt_mag": 1.0}]
        records += [
            {
                "id": branch["id"],
                "name": branch["name"],
                "mag_id": branch["mag_id"],
                "mmin": MMIN,
                "mmax": branch["mag"],
                "b": B_VALUE,
                "dm": DM,
                "wt_mfd": WT_GR,
                "wt_mag": branch["wt_mag"],
            }
            for branch in branches
        ]
    return pd.DataFrame(records)


def characteristic_table(features: list[dict]) -> pd.DataFrame:
    """Return the characteristic rows; the whole MFD weight where there is no GR branch."""
    records = []
    for feature in features:
        branches = magnitude_branches(feature)
        wt_mfd = WT_CHAR if has_gr(branches[1]["mag"]) else 1.0
        records += [
            {
                "id": branch["id"],
                "name": branch["name"],
                "mag_id": branch["mag_id"],
                "m": branch["mag"],
                "sig_m": SIG_M,
                "n_sig": N_SIG,
                "wt_mfd": wt_mfd,
                "wt_mag": branch["wt_mag"],
            }
            for branch in branches
        ]
    return pd.DataFrame(records)


def dumps_readable(collection: dict) -> str:
    """Return indented JSON with each coordinate array on a single line."""
    text = json.dumps(collection, indent=2)
    return re.sub(
        r"\[\s*(-?[\d.eE+-]+(?:,\s*-?[\d.eE+-]+)+)\s*\]",
        lambda m: "[" + re.sub(r"\s+", " ", m[1]) + "]",
        text,
    )


def write_geojson(features: list[dict], path: Path) -> None:
    """Write id, name, and the unchanged raw geometry of each fault as a FeatureCollection."""
    collection = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": feature["id"],
                "geometry": feature["geometry"],
                "properties": {"name": feature["properties"]["name"]},
            }
            for feature in features
        ],
    }
    path.write_text(dumps_readable(collection), encoding="utf-8")


def check_ids(features: list[dict], parent_id_path: Path) -> None:
    """Raise ValueError unless fault ids are unique and match the single rows of parent_id.csv."""
    ids = [feature["id"] for feature in features]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate fault ids")

    parents = pd.read_csv(parent_id_path)
    single_ids = set(parents.loc[parents["source"] == "single", "parent_id"])
    mismatched = sorted(set(ids) ^ single_ids)
    if mismatched:
        raise ValueError(f"Fault ids differ from single parents in {parent_id_path}: {mismatched}")


def main() -> None:
    """Write the four derived crustal fault files for the model."""
    data_dir = Path(__file__).resolve().parent.parent
    fault_dir = data_dir / "RawData" / MODEL / "active-crust" / "fault"
    out_dir = data_dir / "DerivedData" / MODEL
    print(f"Processing {fault_dir}")

    features = read_features(fault_dir)
    check_ids(features, parent_id_path=out_dir / "parent_id.csv")
    tables = {
        "faults_crustal_data.csv": data_table(features),
        "faults_crustal_gr.csv": gr_table(features),
        "faults_crustal_characteristic.csv": characteristic_table(features),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out_dir / name, index=False)
        print(f"✅ Saved {len(table)} records to {out_dir / name}")
    write_geojson(features, out_dir / "faults_crustal.geojson")
    print(f"✅ Saved {len(features)} features to {out_dir / 'faults_crustal.geojson'}")


if __name__ == "__main__":
    main()
