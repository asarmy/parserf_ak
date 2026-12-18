# parserf_ak

**parserf_ak** gives structured, raw access to the USGS NSHM Alaska 2023 (v3.0.1) gridded seismicity
data. It loads the source spatial PDFs and magnitude frequency distribution (MFD) logic-tree
branches as found in the model files, with no calculations or averaging, so downstream consumers
(such as PSHA source-model builders) can apply their own logic. Currently only the gridded
seismicity is supported: crustal, intraslab (slab), interface lo-mag (M5-7), and interface hi-mag
(M7-8). Faults, zones, and the remaining interface sections are planned.

## Supported Models

| `FaultModel` value         | Model                                             |
| -------------------------- | ------------------------------------------------- |
| `FaultModel.NSHMP_2023_AK` | USGS NSHM Alaska 2023 v3.0.1 (gridded seismicity) |

## Installation

Text

## User Guide

Consider the package architecture:

```
            GridModelDataset                 <- data layer: locate + load + cache raw tables
          (FaultModel.NSHMP_2023_AK)            (the single source of truth)
                       |
       +---------------+---------------+-------------------+
       |               |               |                   |
   .crustal          .slab      .interface_lo_mag   .interface_hi_mag     <- GridView
                                                                              (one per grid)
                       |
                each view exposes:
                .pdf(declustering, smoothing)  -> raw spatial PDF (DataFrame)
                                                  (interface_hi_mag: .pdf() takes no arguments)
                .mfd_branches                  -> raw MFD logic-tree branches (list[MfdBranch])

   selection.py
   GridSelection(pdf_df, lat, lon, dist_km)    -> PDF nodes near a site, nearest first
```

### 1. Load a grid dataset

```python
from parserf_ak import Declustering, FaultModel, GridModelDataset, GridSelection, Smoothing

ds = GridModelDataset(FaultModel.NSHMP_2023_AK)

# Spatial PDFs are DataFrames, read on first use and cached.
# They are shared objects, so copy before modifying.
# Crustal columns: lon, lat, mMax, pdf (mMax is NaN at most nodes)
pdf = ds.crustal.pdf(Declustering.GK, Smoothing.ADAPTIVE)

# The interface hi-mag (M7-8) grid has a single uniform PDF, so no arguments
hi_mag = ds.interface_hi_mag.pdf()

# Raw MFD logic-tree branches
for branch in ds.crustal.mfd_branches:
    print(branch.id, branch.weight, branch.type, branch.params)

# Grid nodes within 200 km of a site, nearest first, with a dist_km column
r85 = ds.crustal.pdf(Declustering.R85, Smoothing.ADAPTIVE)
gs = GridSelection(r85, lat=64.84, lon=-147.72, dist_km=200)
gs.grid
```

## FAQ

Text

## Data Development

Text

### Derived Data

Text

## Documentation

Text

## Credits

Portions of this code were generated or refined with the assistance of AI tools. The concept and
code architecture/design are the original work of the author.

If you use this software, please cite it using the DOI....
