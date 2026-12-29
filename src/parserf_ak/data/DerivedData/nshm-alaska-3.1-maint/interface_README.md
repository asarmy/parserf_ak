# Subduction interface (Aleutian Arc)

> **Note:** in `interface_ruptures.csv`, for each case (1_seg, 2_seg, 3_seg), the geologic narrow
> and wide rows are identical except for `seismogenic_zone`, `ids` (each structure has its own
> section ids; wide = narrow + 20) and the structure in `name2`

- Source: USGS NSHM Alaska 2023, 3.1-maint branch, `subduction/interface/Aleutian Arc`
- Raw copy: `RawData/nshm-alaska-3.1-maint/subduction/interface/`
- Built by `scripts/get_interface_sections.py` and `scripts/get_interface_rupture_sets.py`
- Raw values reorganized only; nothing computed

## Data path

```
RawData/nshm-alaska-3.1-maint/subduction/interface/
│
├── features/*.geojson (42)               one file per section: id, name, upper + lower trace
│     └──────────────────────────────────► interface_sections.geojson
│
├── {1-section,2-sections,3-sections}/    one rupture-set.json per rupture set (106)
│   └── .../rupture-set.json                name, id, sections [ids], mfd-tree (key)
│         │                                  │
│         │        ┌── mfd-map.json ◄────────┘  key ─► magnitude branches M1-M4, each {m, rate}
│         ▼        ▼
└─────────► interface_ruptures.csv
              segmentation, deformation_model, seismogenic_zone, name, name2, ids,
              mag_id, m, rate, wt_mag
```

- One CSV row = one magnitude branch of one `rupture-set.json` (424 rows)
- `ids` = section ids, e.g. `4822-4823-4824`; ids are in `interface_sections.geojson`
  (raw rupture-set `id` dropped)
- Geometry = raw MultiLineString: upper trace, then lower trace; depth in km, positive down
- `upper_depth_km` and `lower_depth_km` are read from the geometry and are blank (null) where the
  depth varies along a section
- Each magnitude branch (M1-M4) is one magnitude and rate (no variation added by the engine config)

## Structures

- narrow: geologic, 14-40 km deep
- wide: geologic, 8-50 km deep; same mags and rates as narrow (shared raw `mfd-tree`)
- geodetic: locked-patch footprints, 8-45 km deep; 1_seg only

| Name                 | narrow | wide | geodetic |
| -------------------- | ------ | ---- | -------- |
| Yakataga             | 4820   | 4840 | 4860     |
| Prince William Sound | 4821   | 4841 | 4861     |
| Kenai                | 4822   | 4842 | 4862     |
| Barren Islands       | 4823   | 4843 | 4863     |
| Kodiak               | 4824   | 4844 | 4864     |
| Semidi               | 4825   | 4845 | 4865     |
| Shumagin             | 4826   | 4846 | 4866     |
| Sanak                | 4827   | 4847 | 4867     |
| Fox Islands          | 4828   | 4848 | 4868     |
| Andreanof            | 4829   | 4849 | 4869     |
| Adak                 | 4830   | 4850 | 4870     |
| Amchitka             | 4831   | 4851 | 4871     |
| Attu                 | 4832   | 4852 | 4872     |
| Komandorski          | 4833   | 4853 | 4873     |

## GOTCHAS: Segmentation scenarios (1_seg, 2_seg, 3_seg)

- The 1/2/3 cases are epistemic uncertainty; within each case, there are many scenarios that are
  aleatory
- **1_seg**: each section ruptures alone
- **2_seg, 3_seg**: this is _not_ a count of the number of sections that rupture together, despite
  the USGS's naming
  - For example, the 2_seg has a 3-section set, and the 3_seg has 4-section sets
  - Instead, this is just their way of considering some adjacent sections _may_ rupture together,
    whereas others remain alone
  - "Gotcha": Sections that _do_ rupture together can _also rupture alone_ (moment-balancing)
  - "The multi-section rupture rates honor the single-section rates, with any leftover in a
    particular section modeled as a single-section rupture with a rate that makes up the
    difference..." (Powers et al., 2024)
  - So this means a section's rates in any 2_seg or 3_seg scenario add up to its 1_seg rate
- Yakataga, Shumagin and Sanak always rupture alone, so they are the same across the 1/2/3 seg
  cases

Moment Balancing Example: Barren Islands (narrow), rate of each magnitude branch (M1-M4)

| Scenario | Rupture set                      | Rate       | Rate Sum   |
| -------- | -------------------------------- | ---------- | ---------- |
| 1_seg    | Barren Islands                   | 2.2676e-03 | 2.2676e-03 |
| 2_seg    | Barren Islands                   | 1.1338e-03 | -          |
| 2_seg    | Kenai - Barren - Kodiak          | 1.1338e-03 | 2.2676e-03 |
| 3_seg    | PWS - Kenai - Barren - Kodiak    | 1.1338e-03 | -          |
| 3_seg    | Kenai - Barren - Kodiak - Semidi | 1.1338e-03 | 2.2676e-03 |

- 2_seg: Kenai - Barren - Kodiak and Barren alone, rates split equally
- 3_seg: two different multi-section scenarios, rates split equally, no Barren-only rupture

Magnitude and rate example: Barren Islands (narrow), by magnitude branch

| Scenario | Rupture set             | Branch | Magnitude | Rate       |
| -------- | ----------------------- | ------ | --------- | ---------- |
| 1_seg    | Barren Islands          | M1     | 8.14      | 2.2676e-03 |
| 2_seg    | Barren Islands          | M1     | 8.14      | 1.1338e-03 |
| 2_seg    | Kenai - Barren - Kodiak | M1     | 8.86      | 1.1338e-03 |
| 1_seg    | Barren Islands          | M2     | 8.33      | 2.2676e-03 |
| 2_seg    | Barren Islands          | M2     | 8.33      | 1.1338e-03 |
| 2_seg    | Kenai - Barren - Kodiak | M2     | 9.16      | 1.1338e-03 |

- The Barren-only rupture has the same magnitudes in 1_seg and 2_seg (M3 8.11, M4 8.34); only the
  rate differs (note: only 2 of the 4 magnitude branches are shown for brevity)
- Multi-section sets have different magnitudes (larger, as expected)

## GOTCHAS: M7-8 fault ruptures in Figure 3 are omitted

- Figure 3 in Powers et al. (2024) has an "Unsegmented M7-8 ruptures" branch: GR fault ruptures that
  float along the whole arc (narrow and wide)
- These are intentionally **not** included here, because the USGS replaced them before the 3.0.0
  release (the paper used beta version 3.b.7)
  - M7-8 is now modeled as gridded point sources with a uniform spatial PDF
    ([USGS issue #35](https://code.usgs.gov/ghsc/nshmp/nshms/nshm-alaska/-/work_items/35))
  - The fault rupture MFD parameters had not been updated to the full catalog values
    ([USGS issue #36](https://code.usgs.gov/ghsc/nshmp/nshms/nshm-alaska/-/work_items/36))
- In this package, interface M7-8 is the interface hi-mag grid
- "Gotcha": the old MFDs (`aleutian-arc-narrow`, `aleutian-arc-wide`) are still at the bottom of the
  raw `mfd-map.json`, but no rupture set uses them. Adding them to the hi-mag grid would count M7-8
  twice

## Epistemic branches

- This all comes from Figure 3 in Powers et al. (2024) and also in the NSHM Alaska config files
- Segmentation behavior
  - 1_seg, 2_seg, 3_seg weighted 0.3334, 0.3333, 0.3333
  - See the above section for more discussion on this (i.e., 2_seg is not necessarily two
    sections...)
- Deformation model (geologic vs. geodetic)
  - 1_seg cases: equally weighted (0.5/0.5)
  - All other cases: geologic only (1.0) and no geodetic (0.0)
- Note: Aleatory cases for the given Segmentation – Deformation branch should be wedged in here, in
  between the epistemic Deformation and Seismogenic Zone branches
  - The aleatory cases provide all the ruptures and their magnitude-recurrence
  - These only depend on the Segmentation – Deformation branch (and trickle down through
    Seismogenic Zone branches)
- Seismogenic Zone model
  - This represents the width of the subduction zone rupture surface
  - Dependent on the deformation model branch
  - Geodetic deformation model branch
    - Only one seismogenic zone model (no alternatives, 1.0 weight)
    - Based on locked patches from geodetic data
    - Top and bottom vary by section, and sometimes within sections
  - Geologic seismogenic zone model (wide vs. narrow)
    - Wide branch is 8 km depth to 50 km depth (Powers p. 21)
    - Narrow branch is 14 km depth to 40 km depth
    - Equally weighted (0.5/0.5) any time geologic deformation model branch is traversed
- Magnitude-recurrence model
  - There are four magnitude-area scaling branches (M1-M4); the rates go with the magnitude
  - Equally weighted, 0.25 each

## Misc. things

- Geologic structural models (wide an narrow) have the same magnitude-rate pairings for a given
  1/2/3 case; for example, pick any section in 3_seg wide and it will have the same magnitude-rate
  pairings in 3_seg narrow
- Names are cleaned from the raw rupture-set names
  - `name` is the section(s) only, e.g. `Kenai`; `name2` adds the case, e.g. `Kenai (geologic, narrow)`
  - Raw names have a double space, a space before a comma and a trailing number
    (e.g. `Adak - Amchitka  (geologic, narrow, 2)`, `Kenai - Barren - Kodiak (geologic , narrow)`,
    `Adak (geodetic, 1)`)
  - Here: one space, no trailing number, suffix `(geologic, narrow)`, `(geologic, wide)` or `(geodetic)`
  - The same name appears in several cases; the `segmentation` column gives the case
  - Section names in `interface_sections.geojson` match the 1_seg names
