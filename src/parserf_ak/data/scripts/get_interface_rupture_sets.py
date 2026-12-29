"""Build the derived interface rupture-set CSV file from the raw rupture sets and MFD map.

Reads the 106 rupture-set.json files under RawData/nshm-alaska-3.1-maint/subduction/interface/
and the trees in its mfd-map.json, and writes DerivedData/nshm-alaska-3.1-maint/
interface_ruptures.csv, one row per rupture set and magnitude branch (424 rows).

Columns: segmentation, deformation_model, seismogenic_zone, name, name2, ids, mag_id, m, rate,
wt_mag.

Notes
-----
- segmentation is 1_seg, 2_seg, or 3_seg; deformation_model is geologic or geodetic;
  seismogenic_zone is narrow, wide or, for geodetic, "modeled" (the zones come from geodetic
  inversions).
- name2 is the raw rupture-set name with odd spacing fixed and the trailing case number removed
  (the segmentation column gives the case), e.g. "Adak - Amchitka (geologic, narrow)" and
  "Adak (geodetic)". name is the text before the last "(" of the raw name, stripped.
- ids are the section ids joined with "-", e.g. "4822-4823-4824"; they match the ids in
  interface_sections.geojson and parse with parserf_ak._utils._parse_indices. The raw
  rupture-set id (e.g. 104922) is dropped.
- m, rate, and wt_mag are the magnitude, annual rate, and weight of branch mag_id (M1-M4) of the
  rupture set's tree in mfd-map.json. Rates are in scientific notation with 4 decimals. Tree
  weights of source-tree.json (segmentation, geodetic/geologic, narrow/wide) are not applied.
- Rows are ordered by segmentation, then geologic narrow, geologic wide, and geodetic, then raw
  rupture-set id, then mag_id.
- Wide and narrow rupture sets use the same mfd-tree, so they have the same magnitudes and rates.
- The 2_seg and 3_seg scenarios also have single-section sets (Powers et al., 2024: "any leftover
  in a particular section modeled as a single-section rupture with a rate that makes up the
  difference"), so a section's rates over a scenario add up to its 1_seg rate.
- The unused GR trees "aleutian-arc-narrow" and "aleutian-arc-wide" of mfd-map.json are ignored.

Gotchas
-------
- The scenario is not the number of sections: 2_seg has a 3-section set (Kenai - Barren - Kodiak)
  and 3_seg has 4-section sets. Count the ids in the ids column.
- Names are not the raw names: the raw ones have a double space ("Adak - Amchitka  (...)"), a space
  before a comma ("Kenai - Barren - Kodiak (geologic , narrow)"), and a case number in some names
  ("(geologic, narrow, 2)"). The same name is used in several segmentation cases.

Usage
-----
Can be run from any directory:
    uv run python src/parserf_ak/data/scripts/get_interface_rupture_sets.py

Examples
--------
From the project root:
    uv run python src/parserf_ak/data/scripts/get_interface_rupture_sets.py

From the data directory:
    cd src/parserf_ak/data && uv run python scripts/get_interface_rupture_sets.py
"""

import json
import math
import re
from pathlib import Path

import pandas as pd

MODEL = "nshm-alaska-3.1-maint"

# Section ids of each structure, as in the features and interface_sections.geojson.
SECTION_IDS = {
    "narrow": range(4820, 4834),
    "wide": range(4840, 4854),
    "geodetic": range(4860, 4874),
}
SCENARIOS = {"1-section": "1_seg", "2-sections": "2_seg", "3-sections": "3_seg"}
# Number of rupture sets in each (scenario, structure) group, in output row order.
EXPECTED_COUNTS = {
    ("1_seg", "narrow"): 14,
    ("1_seg", "wide"): 14,
    ("1_seg", "geodetic"): 14,
    ("2_seg", "narrow"): 16,
    ("2_seg", "wide"): 16,
    ("3_seg", "narrow"): 16,
    ("3_seg", "wide"): 16,
}
# (deformation_model, seismogenic_zone) of each structure.
MODEL_AND_ZONE = {
    "narrow": ("geologic", "narrow"),
    "wide": ("geologic", "wide"),
    "geodetic": ("geodetic", "modeled"),
}
RUPTURE_SET_KEYS = {"name", "id", "sections", "mfd-tree"}
CASE_NUMBER_PATTERN = re.compile(r", [123]\)$")
BRANCH_IDS = ["M1", "M2", "M3", "M4"]
BRANCH_WEIGHT = 0.25
COLUMNS = [
    "segmentation",
    "deformation_model",
    "seismogenic_zone",
    "name",
    "name2",
    "ids",
    "mag_id",
    "m",
    "rate",
    "wt_mag",
]


def read_rupture_sets(interface_dir: Path) -> list[dict]:
    """Return each raw rupture set with its source_path, scenario, and structure."""
    rupture_sets = []
    for path in sorted(interface_dir.glob("*/**/rupture-set.json")):
        rupture_set = json.loads(path.read_text(encoding="utf-8"))
        if set(rupture_set) != RUPTURE_SET_KEYS:
            raise ValueError(f"{path}: unexpected keys {sorted(rupture_set)}")
        parts = path.parent.relative_to(interface_dir).parts
        # 1-section/geodetic/<set> or <scenario>/geologic/<narrow|wide>/<set>
        structure = "geodetic" if parts[1] == "geodetic" else parts[2]
        rupture_set["source_path"] = "/".join(parts)
        rupture_set["scenario"] = SCENARIOS[parts[0]]
        rupture_set["structure"] = structure
        rupture_sets.append(rupture_set)
    ids = [rupture_set["id"] for rupture_set in rupture_sets]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate rupture-set ids")
    return rupture_sets


def check_mfd_tree(key: str, branches: list[dict]) -> None:
    """Raise if an MFD tree is not four equally weighted SINGLE branches M1-M4."""
    if [branch["id"] for branch in branches] != BRANCH_IDS:
        raise ValueError(f"{key}: branch ids are not {BRANCH_IDS}")
    if not math.isclose(sum(branch["weight"] for branch in branches), 1.0):
        raise ValueError(f"{key}: branch weights do not sum to 1")
    if any(branch["weight"] != BRANCH_WEIGHT for branch in branches):
        raise ValueError(f"{key}: branch weights are not all {BRANCH_WEIGHT}")
    if any(branch["value"]["type"] != "SINGLE" for branch in branches):
        raise ValueError(f"{key}: branches are not all SINGLE")


def sorted_by_raw_id(rupture_sets: list[dict]) -> list[dict]:
    """Return the rupture sets in order of their raw rupture-set id."""
    return sorted(rupture_sets, key=lambda rupture_set: rupture_set["id"])


def clean_name(name: str) -> str:
    """Return the name with single spaces, no space before a comma, and no case number."""
    name = re.sub(r"\s+", " ", name).replace(" ,", ",")
    return CASE_NUMBER_PATTERN.sub(")", name)


def format_rate(rate: float) -> str:
    """Return the rate in scientific notation with 4 decimals, raising if digits would be lost."""
    # Written as text: pandas would otherwise not keep the scientific format.
    text = f"{rate:.4e}"
    if float(text) != rate:
        raise ValueError(f"Rate {rate} has more than 4 decimals in scientific notation")
    return text


def rupture_rows(rupture_set: dict, mfd_map: dict) -> list[dict]:
    """Return one table row per branch of the rupture set's MFD tree."""
    name = rupture_set["name"]
    tree = rupture_set["mfd-tree"]
    if tree not in mfd_map:
        raise ValueError(f"{name}: mfd-tree {tree} is not in mfd-map.json")
    check_mfd_tree(tree, mfd_map[tree])

    sections = rupture_set["sections"]
    allowed = SECTION_IDS[rupture_set["structure"]]
    if sections != sorted(sections) or not set(sections) <= set(allowed):
        raise ValueError(f"{name}: sections {sections} are not in {rupture_set['structure']}")

    deformation_model, seismogenic_zone = MODEL_AND_ZONE[rupture_set["structure"]]
    common = {
        "segmentation": rupture_set["scenario"],
        "deformation_model": deformation_model,
        "seismogenic_zone": seismogenic_zone,
        "name": name.rsplit("(", maxsplit=1)[0].strip(),
        "name2": clean_name(name),
        "ids": "-".join(str(section) for section in sections),
    }
    return [
        common
        | {
            "mag_id": branch["id"],
            "m": branch["value"]["m"],
            "rate": format_rate(branch["value"]["rate"]),
            "wt_mag": branch["weight"],
        }
        for branch in mfd_map[tree]
    ]


def main() -> None:
    """Write the derived interface rupture-set CSV file for the model."""
    data_dir = Path(__file__).resolve().parent.parent
    interface_dir = data_dir / "RawData" / MODEL / "subduction" / "interface"
    out_dir = data_dir / "DerivedData" / MODEL
    print(f"Processing {interface_dir}")

    mfd_map = json.loads((interface_dir / "mfd-map.json").read_text(encoding="utf-8"))
    rupture_sets = read_rupture_sets(interface_dir)
    if len(rupture_sets) != sum(EXPECTED_COUNTS.values()):
        raise ValueError(
            f"Expected {sum(EXPECTED_COUNTS.values())} rupture sets, got {len(rupture_sets)}"
        )
    rows = []
    for (scenario, structure), expected in EXPECTED_COUNTS.items():
        group = [
            rupture_set
            for rupture_set in rupture_sets
            if (rupture_set["scenario"], rupture_set["structure"]) == (scenario, structure)
        ]
        if len(group) != expected:
            raise ValueError(f"{scenario} {structure}: expected {expected} sets, got {len(group)}")
        group_rows = [
            row
            for rupture_set in sorted_by_raw_id(group)
            for row in rupture_rows(rupture_set=rupture_set, mfd_map=mfd_map)
        ]
        if len({(row["ids"], row["mag_id"]) for row in group_rows}) != len(group_rows):
            raise ValueError(f"{scenario} {structure}: duplicate ids")
        rows.extend(group_rows)

    table = pd.DataFrame(rows, columns=COLUMNS)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "interface_ruptures.csv"
    table.to_csv(path, index=False)
    print(f"✅ Saved {len(table)} records to {path}")


if __name__ == "__main__":
    main()
