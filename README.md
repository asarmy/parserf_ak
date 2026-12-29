# parserf_ak

[![PyPI version](https://img.shields.io/pypi/v/parserf-ak.svg)](https://pypi.org/project/parserf-ak/)

**parserf_ak** gives structured, raw access to the USGS NSHM Alaska 2023 seismic source model. It
loads the model files so downstream consumers (such as PSHA source-model builders) can apply their
own logic. Five source types are supported:

- **Crustal faults:** 77 faults with no fault-to-fault connectivity, with characteristic and
  Gutenberg-Richter (GR) magnitude frequency distributions (MFDs).
- **Fault system:** the Denali-Fairweather fault system, a UCERF3-type rupture forecast.
- **Subduction interface (M8+):** the sections of the Aleutian Arc and their "segmented" ruptures.
- **Crustal zones:** five areal sources that represent active shallow crustal shear zones.
- **Grids:** the gridded seismicity of the crust, slab, and interface (M5-7 and M7-8).

## Documentation

This README.md and the example notebooks, as discussed below, currently serve as the documentation.
Future updates will include an API on ReadTheDocs.

## Supported Models

| `FaultModel` value         | Model                 |
| -------------------------- | --------------------- |
| `FaultModel.NSHMP_2023_AK` | USGS NSHM Alaska 2023 |

The data are from the `3.1-maint` branch of the USGS nshm-alaska repository, which is not a tagged
release at the time of writing. It was downloaded in 12/2026 and was last modified by the USGS in
12/2025. It differs from the `3.0.1` release only in the fault system `ruptures.csv` files: `3.0.1`
omitted the ruptures of `Fairweather (north)` (parent 4039) by mistake.

There are two deformation models, `geologic` and `geodetic`. They apply to the crustal faults, the
fault system, and the interface. Each dataset holds both.

## Installation

Text

## User Guide

The example notebooks show everything below in more detail, with tables and maps:

| Notebook                                              | Contents                                |
| ----------------------------------------------------- | --------------------------------------- |
| [`1-overview`](examples/1-overview.ipynb)             | the five datasets and their main tables |
| [`2-crustal_faults`](examples/2-crustal_faults.ipynb) | crustal faults                          |
| [`3-fault_system`](examples/3-fault_system.ipynb)     | Denali-Fairweather fault system         |
| [`4-interface`](examples/4-interface.ipynb)           | subduction interface (M8+)              |
| [`5-shear_zones`](examples/5-shear_zones.ipynb)       | crustal shear zones                     |
| [`6-grids`](examples/6-grids.ipynb)                   | grids                                   |
| [`7-queries`](examples/7-queries.ipynb)               | find sources by name or near a site     |

### Datasets and facades

The dataset gives you everything. A facade gives you one part of it, by name or index. A selection
gives you several parts, by id. All three have `.data` (attributes and geometry) and `.mfd` (MFD
parameters or ruptures).

| Dataset (everything)  | Facade (one part)                | Selection (several parts, by id) |
| --------------------- | -------------------------------- | -------------------------------- |
| `CrustalFaultDataset` | `CrustalFault`                   | `CrustalFaultSelection`          |
| `FaultSystemDataset`  | `FaultSubsection`, `ParentFault` | `ParentSelection`                |
| `InterfaceDataset`    | `InterfaceSection`               | `InterfaceSelection`             |

Zones and grids are the exceptions, since they have no `.data`: `ZoneDataset`, `Zone`, and
`ZoneSelection` have their tables directly, and each grid of `GridDataset` has only `mfd` and
`nodes()`.

Load only the datasets you need. They do not depend on each other.

```python
from parserf_ak import (
    CrustalFaultDataset,
    FaultModel,
    FaultSystemDataset,
    GridDataset,
    InterfaceDataset,
    ZoneDataset,
)

model = FaultModel.NSHMP_2023_AK

faults = CrustalFaultDataset(model)
system = FaultSystemDataset(model)
interface = InterfaceDataset(model)
zones = ZoneDataset(model)
grids = GridDataset(model)
```

Each section below has the access tree of one dataset. `[T]` marks a table (a DataFrame or
GeoDataFrame). Names with parentheses are methods that take filters that are optional in most
cases.

### Crustal faults

```
faults
├─ .data
│   └─ .faults                [T] fault attributes and geometry
└─ .mfd
    ├─ .characteristic()      [T] characteristic MFD parameters
    └─ .gr()                  [T] GR MFD parameters
```

```python
from parserf_ak import CrustalFault

faults.data.faults                                     # all faults (note: loaded at beginning)
faults.mfd.gr(deformation_model="geologic")

fault = CrustalFault(faults, name="Castle Mountain")   # one fault
fault.data.dip
fault.data.slip_rate                                   # mm/yr, for each deformation model
fault.mfd.characteristic()
```

The two deformation models differ only in slip rate, so the slip rates are in the `mfd` tables, not
in `data.faults`.

### Fault system

```
system
├─ .data
│   ├─ .parents               [T] parent faults
│   └─ .subsections           [T] subsections of the parent faults
└─ .mfd
    └─ .ruptures()            [T] magnitudes, rates, and geometry
```

There are three levels:

| Level             | Identifier  | Name            | Example                                   |
| ----------------- | ----------- | --------------- | ----------------------------------------- |
| Subsection (738)  | `index`     | `name`, `name2` | `Denali West (100)`, `Denali (west) (49)` |
| Parent fault (15) | `parent_id` | `parent_name2`  | `Denali (west)` (4002)                    |
| Arm (5)           | parent ids  | `parent_name`   | `Denali West` (4001 to 4005)              |

An arm is a group of parent faults. The example subsection has `index` 100. Its two names are
numbered along the arm (`name`) and along the parent fault (`name2`).

```python
from parserf_ak import FaultSubsection, ParentFault

system.data.subsections                            # all subsections (note: loaded at beginning)
system.mfd.ruptures(deformation_model="geologic")  # all ruptures

arm = ParentFault(system, name="Denali West")          # an arm
parent = ParentFault(system, name2="Denali (west)")    # one parent fault
subsection = FaultSubsection(system, index=100)        # one subsection

arm.data.subsections
arm.mfd.ruptures(deformation_model="geologic")     # ruptures that the arm participates in
arm.mfd.cumulative(deformation_model="geologic")   # cumulative MFD, N(M ≥ m)
```

The deformation models are epistemic alternatives, so you cannot sum `rate` across them.

`mfd.cumulative()` is available for a subsection, a parent fault, an arm, or a `ParentSelection`.
Note that the cumulative MFD for a parent or arm is built from the ruptures that the parent (or
arm) participates in, not from the MFDs of its subsections, so each rupture is counted only once.

### Subduction interface (M8+)

```
interface
├─ .data
│   └─ .sections              [T] section attributes and geometry
└─ .mfd
    └─ .ruptures()            [T] magnitudes, rates, and geometry
```

```python
from parserf_ak import InterfaceSection

interface.data.sections                            # all segments (note: loaded at beginning)
interface.mfd.ruptures(segmentation="2_seg", seismogenic_zone="narrow")

kenai = InterfaceSection(interface, name="Kenai")  # one section, in all three seismogenic zones
kenai.data.sections
kenai.mfd.ruptures()                               # ruptures that include Kenai
```

The segmentations (`1_seg`, `2_seg`, and `3_seg`), seismogenic zones (`narrow`, `wide`, and
`modeled`), deformation models, and magnitudes are epistemic alternatives, so you cannot sum `rate`
across any of them. The M7-8 interface seismicity is a grid, `grids.interface_hi_mag`.

### Crustal zones

```
zones
├─ .polygons                  [T] zone attributes and outlines
├─ .mfd                       [T] GR MFD parameters, except the a-values
└─ .nodes                     [T] grid nodes, with their a-values
```

```python
from parserf_ak import Zone

zones.polygons                                     # all zones (note: loaded at beginning)

cook_inlet = Zone(zones, name="Cook Inlet")        # one zone
cook_inlet.strike
cook_inlet.nodes
```

### Grids

```
grids
├─ .crustal                   crustal grid
├─ .slab                      intraslab grid
├─ .interface_lo_mag          interface grid, M5-7
└─ .interface_hi_mag          interface grid, M7-8

each grid
├─ .nodes()                   [T] nodes and spatial PDF
└─ .mfd                       [T] MFD parameters
```

```python
grids.slab.mfd                                              # allgrids  (note: loaded at beginning)
grids.slab.nodes(declustering="gk", smoothing="adaptive")   # one of six PDFs
grids.interface_hi_mag.nodes()                              # one uniform PDF, so no arguments
```

The six PDFs are the combinations of `declustering` (`gk`, `nn`, or `r85`) and `smoothing`
(`adaptive` or `fixed`). With no arguments, `nodes()` returns all six, so you cannot sum `pdf` over
the full table.

### Queries

`get_sources_near` finds everything near a site. The result has the same tables as the datasets,
for the nearby sources only.

```python
from parserf_ak import get_sources_near

near = get_sources_near(
    [faults, system, interface, zones, grids], lat=63.39, lon=-148.95, dist_km=100
)

near.summary()                                     # nearby sources and distances
near.crustal.faults.data.faults
near.crustal.system.mfd.ruptures(deformation_model="geologic")
near.crustal.zones.nodes
near.interface.data.sections
near.slab.nodes(declustering="gk", smoothing="adaptive")
```

To edit the list of sources first, get the ids, by name or near a site, and give them to a
selection:

```python
from parserf_ak import CrustalFaultSelection, get_crustal_faults_list

ids = get_crustal_faults_list(faults, lat=63.39, lon=-148.95, dist_km=100)
ids = ids + faults.get_fault_ids(name="Patton Bay")
CrustalFaultSelection(faults, ids).data.faults
```

The other source types work the same way. See [`7-queries`](examples/7-queries.ipynb) for all of
the queries and the full access tree of `near`.

## Gotchas

**Weights are not applied.** Rates and a-values _do not_ include these logic-tree weights. You have
to apply them yourself.

| Source         | Branch            | Weight (per USGS)                                       |
| -------------- | ----------------- | ------------------------------------------------------- |
| Crustal faults | deformation model | `geologic` 2/3, `geodetic` 1/3                          |
|                | MFD, magnitude    | `wt_mfd`, `wt_mag` columns                              |
| Fault system   | deformation model | `geologic` 2/3, `geodetic` 1/3                          |
| Interface      | segmentation      | 1/3 each                                                |
|                | deformation model | `1_seg`: 1/2 each; `2_seg` and `3_seg`: `geologic` only |
|                | seismogenic zone  | `narrow` and `wide`: 1/2 each; `modeled`: 1             |
|                | magnitude         | `wt_mag` column                                         |
| Crustal zones  | zone              | Cook Inlet and Kodiak Shelf: 1; the other three: 1/3    |
| Grids          | declustering      | `gk` 0.4, `nn` 0.4, `r85` 0.2                           |
|                | smoothing         | `adaptive` 0.6, `fixed` 0.4                             |
|                | MFD               | `weight` column                                         |

The fault system rates implicitly include the GR and characteristic MFD weights, as well as the
Mmax weights. The raw USGS files label these branches in comment lines for the interested user. The
deformation models are handled separately and don't have the weights included.

**The a-values are incremental, not cumulative.** See the a-value section of
[`6-grids`](examples/6-grids.ipynb). Also see Powers et al. (2024). The zone a-values are computed
by this package so that they are similar to grid values as presented by the USGS (i.e., computed as
the log10 of the USGS `rate` column).

In this package, selections are not limited to the distance because a selection is based on an id,
not a site. For example, `ParentSelection` has all of the subsections and ruptures of its parent
faults. For distance screening, use the `near`. Geometries are not cut off at the distance (i.e.,
any fault within the distance is included intact). The tables of subsections, zone nodes, and grid
nodes have only the rows within the distance.

Some columns are computed by this package. For the crustal faults, these are `dip_direction`
(azimuth from the first to the last trace vertex, plus 90 degrees, as in the USGS hazard engine),
`width_km`, and `area_km2`. For the subsections, they are `length_km`, `width_km`, and `area_km2`.

For the Denali – Totschunda Fault System, the rupture traces are joined across gaps of up to 2 m.
The USGS subsections have a 1.6 m gap where Totschunda - Connector meets the Fairweather faults.
This appears to be a rounding error in the 5th decimal place of the cooridnates rather than a
delinerate choice. The individual subsections keep the exact USGS coordinates.

## Data Development

### Original Data Sources

- USGS model files:
  [nshm-alaska, `3.1-maint` branch](https://code.usgs.gov/ghsc/nshmp/nshms/nshm-alaska/-/tree/3.1-maint)
- Paper: [Powers et al. (2024)](https://doi.org/10.1177/87552930241266741), the 2023 Alaska
  National Seismic Hazard Model

The files that the package needs are copied to `src/parserf_ak/data/RawData`. The fault system
sections and ruptures, and the grids, are read directly from there.

### Derived Data

The other sources are read from tables in `src/parserf_ak/data/DerivedData`, which are built from
the original files by the scripts in `src/parserf_ak/data/scripts`:

| Script                          | Builds                                                 |
| ------------------------------- | ------------------------------------------------------ |
| `get_crustal_fault_model.py`    | crustal faults: attributes, traces, and MFD parameters |
| `get_interface_sections.py`     | interface sections                                     |
| `get_interface_rupture_sets.py` | interface ruptures, magnitudes, and rates              |
| `get_crustal_zones.py`          | crustal zones: polygons, MFD parameters, and nodes     |
| `create_parent_ids.py`          | parent fault ids and names                             |

For details, see the notes on the
[parent fault names](src/parserf_ak/data/DerivedData/nshm-alaska-3.1-maint/faults_crustal_README.md)
and the
[interface](src/parserf_ak/data/DerivedData/nshm-alaska-3.1-maint/interface_README.md).

## Documentation

See the notebooks in [`examples`](examples), listed in the [User Guide](#user-guide). Each class
and function also has a docstring (e.g., `help(ParentFault)`).

## Credits

Portions of this code were generated or refined with the assistance of AI tools. The concept and
code architecture/design are the original work of the author.

If you use this software, please cite it using the DOI....
