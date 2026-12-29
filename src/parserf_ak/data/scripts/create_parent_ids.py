"""Extract crustal fault parent IDs from the single-fault and fault system files.

For each model data directory:
- Read active-crust/system/*/sections.geojson and name each system parent-id from SYSTEM_NAMES,
  because the section names are arm names shared by several parent ids; that name is parent_name2,
  and the arm name, without its section index suffix like (0), is parent_name
- Read active-crust/fault/*.geojson, where each file is one parent fault and parent_name2 is the
  same as parent_name
- Save parent_id, parent_name, parent_name2, and source as parent_id.csv in the corresponding
  DerivedData subdirectory

Usage
-----
Can be run from any directory:
    uv run python src/parserf_ak/data/scripts/create_parent_ids.py

Examples
--------
From the project root:
    uv run python src/parserf_ak/data/scripts/create_parent_ids.py

From the data directory:
    cd src/parserf_ak/data && uv run python scripts/create_parent_ids.py
"""

import json
from pathlib import Path

import geopandas as gpd
import pandas as pd

# Taken from active-crust/fault/README.md in the nshm-alaska model.
SYSTEM_NAMES = {
    4001: "Denali (Boss Creek)",
    4002: "Denali (west)",
    4003: "Denali (center, west)",
    4004: "Denali (center, middle)",
    4005: "Denali (center, east)",
    4006: "Denali (east, north)",
    4007: "Denali (east, middle)",
    4008: "Denali (east, south)",
    4020: "Totschunda",
    4022: "Connector (inferred)",
    4039: "Fairweather (north)",
    4040: "Fairweather (south)",
    4041: "Queen Charlotte (north)",
    4042: "Queen Charlotte (center)",
    4043: "Queen Charlotte (south)",
}


def system_parents(crust_dir: Path) -> pd.DataFrame:
    """Return the fault system parents found in any deformation model."""
    sections = pd.concat(
        [
            gpd.read_file(path)[["parent-id", "name"]]
            for path in sorted(crust_dir.glob("system/*/sections.geojson"))
        ],
        ignore_index=True,
    )
    parents = pd.DataFrame(
        {
            "parent_id": sections["parent-id"],
            "parent_name": sections["name"].str.replace(r"\s*\(\d+\)\s*$", "", regex=True),
        }
    ).drop_duplicates()

    unnamed = sorted(set(parents["parent_id"]) - SYSTEM_NAMES.keys())
    if unnamed:
        raise ValueError(f"No name in SYSTEM_NAMES for system parent ids {unnamed}")

    parents["parent_name2"] = parents["parent_id"].map(SYSTEM_NAMES)
    parents["source"] = "system"
    return parents[["parent_id", "parent_name", "parent_name2", "source"]]


def single_parents(crust_dir: Path) -> pd.DataFrame:
    """Return one parent per single-fault GeoJSON feature."""
    records = []
    for path in sorted(crust_dir.glob("fault/*.geojson")):
        # Each file is a bare Feature; json keeps its top-level id, which geopandas may drop.
        feature = json.loads(path.read_text(encoding="utf-8"))
        records.append(
            {
                "parent_id": feature["id"],
                "parent_name": feature["properties"]["name"],
                "parent_name2": feature["properties"]["name"],
                "source": "single",
            }
        )
    return pd.DataFrame(records)


def main() -> None:
    """Write parent_id.csv for every model directory under RawData."""
    data_dir = Path(__file__).resolve().parent.parent
    derived_dir = data_dir / "DerivedData"

    for folder in sorted((data_dir / "RawData").iterdir()):
        if not folder.is_dir() or folder.name.startswith("."):
            continue

        crust_dir = folder / "active-crust"
        print(f"Processing {crust_dir}")

        parents = pd.concat(
            [single_parents(crust_dir), system_parents(crust_dir)], ignore_index=True
        ).sort_values("parent_id")

        for column in ("parent_id", "parent_name2"):
            duplicates = parents.loc[parents[column].duplicated(), column].tolist()
            if duplicates:
                raise ValueError(f"Duplicate {column} values: {duplicates}")

        out_dir = derived_dir / folder.name
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / "parent_id.csv"
        parents.to_csv(csv_path, index=False)

        print(f"✅ Saved {len(parents)} records to {csv_path}")


if __name__ == "__main__":
    main()
