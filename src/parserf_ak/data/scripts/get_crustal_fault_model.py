"""Build the derived crustal single-fault tables from the raw fault GeoJSON files.

Reads the 77 files in RawData/nshm-alaska-v3.0.1/active-crust/fault/*.geojson and writes, into
DerivedData/nshm-alaska-v3.0.1/:
- faults_crustal_data.csv: geometry, slip rates and magnitudes, one row per fault
- faults_crustal_gr.csv: Gutenberg-Richter MFD parameters and weight ("partial-rupture")
- faults_crustal_characteristic.csv: characteristic MFD parameters and weight ("single-rupture")
- faults_crustal.geojson: id, name and trace of each fault

The nshmp-lib model's mfd-map.json, mfd-config.json and rate-tree.json are not read; the values
they would supply are instead in the constants below.

Notes
-----
- The GR and characteristic branches follow nshmp-lib 1.7.22 (FaultRuptureSet.updateGr and
  hasEpistemic). For a fault with mag <= MMIN the engine replaces the PARTIAL branch with SINGLE at
  the fault magnitude, so both branches are characteristic: wt_gr = 0, wt_char = 1.0 and mmin, b
  and dm are NaN (11 faults).
- The epistemic magnitudes (mag_low, mag_high) apply to every SINGLE branch, so they stay valid
  for the characteristic branch even where mag_low < MMIN. The GR branch uses them only where
  gr_epistemic is True, that is mag - DM/2 - MAG_UNC > MMIN. For MMIN < mag <= 6.65 the GR branch
  is kept at WT_GR without epistemic branches (4 faults, including Chedotlothna).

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
from pathlib import Path

import numpy as np
import pandas as pd

MODEL = "nshm-alaska-v3.0.1"

# Values the model keeps in mfd-map.json, mfd-config.json and rate-tree.json.
MMIN = 6.5
B_VALUE = 0.82
DM = 0.1
WT_GR = 0.5
WT_CHAR = 0.5
SIG_M = 0.12
N_SIG = 2
MAG_UNC = 0.1
MAG_WT_PREF, MAG_WT_LOW, MAG_WT_HIGH = 0.334, 0.333, 0.333
RND = 2


def read_features(fault_dir: Path) -> list[dict]:
    """Return the raw feature of each fault file, sorted by id."""
    features = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(fault_dir.glob("*.geojson"))
    ]
    return sorted(features, key=lambda feature: feature["id"])


def data_table(features: list[dict]) -> pd.DataFrame:
    """Return geometry, slip rates and magnitudes, one row per fault."""
    records = []
    for feature in features:
        props = feature["properties"]
        # Three raw magnitudes are JSON numbers and the rest are strings; float() takes both.
        mag = float(props["magnitude"])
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
                "mag": mag,
                "mag_low": round(mag - MAG_UNC, RND),
                "mag_high": round(mag + MAG_UNC, RND),
                "mag_wt_pref": MAG_WT_PREF,
                "mag_wt_low": MAG_WT_LOW,
                "mag_wt_high": MAG_WT_HIGH,
            }
        )
    return pd.DataFrame(records)


def gr_table(data: pd.DataFrame) -> pd.DataFrame:
    """Return the Gutenberg-Richter parameters; NaN where the fault has no GR branch."""
    has_gr = data["mag"] > MMIN
    # GR epistemic branches are dropped when the lowest one would not reach above MMIN.
    has_epistemic = (data["mag"] - DM / 2 - MAG_UNC).round(6) > MMIN
    return pd.DataFrame(
        {
            "id": data["id"],
            "name": data["name"],
            "wt_gr": np.where(has_gr, WT_GR, 0.0),
            "mmin": np.where(has_gr, MMIN, np.nan),
            "b": np.where(has_gr, B_VALUE, np.nan),
            "dm": np.where(has_gr, DM, np.nan),
            "gr_epistemic": has_gr & has_epistemic,
        }
    )


def characteristic_table(data: pd.DataFrame) -> pd.DataFrame:
    """Return the characteristic parameters; the whole weight where there is no GR branch."""
    return pd.DataFrame(
        {
            "id": data["id"],
            "name": data["name"],
            "wt_char": np.where(data["mag"] > MMIN, WT_CHAR, 1.0),
            "sig_m": SIG_M,
            "n_sig": N_SIG,
        }
    )


def write_geojson(features: list[dict], path: Path) -> None:
    """Write id, name and the unchanged raw geometry of each fault as a FeatureCollection."""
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
    path.write_text(json.dumps(collection), encoding="utf-8")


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
    data = data_table(features)
    tables = {
        "faults_crustal_data.csv": data,
        "faults_crustal_gr.csv": gr_table(data),
        "faults_crustal_characteristic.csv": characteristic_table(data),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out_dir / name, index=False)
        print(f"✅ Saved {len(table)} records to {out_dir / name}")
    write_geojson(features, out_dir / "faults_crustal.geojson")
    print(f"✅ Saved {len(features)} features to {out_dir / 'faults_crustal.geojson'}")


if __name__ == "__main__":
    main()
