"""Data access layer for the NSHM Alaska 2023 crustal fault, subduction interface, crustal zone,
gridded seismicity, and fault system models.

Fault system notes (``FaultSystemDataset``):

- Both deformation models are in one dataset. The rates in each ``ruptures.csv`` already include
  the GR/characteristic and mMax branch weights, but not the deformation model weights (geologic
  2/3, geodetic 1/3), so rates must not be added across deformation models.
- The two deformation models differ only in rupture rates and subsection slip rates.
- Each ``ruptures.csv`` stacks six branches (GR with mMax 7.8, 7.9, 8.0, then characteristic
  with m 7.8, 7.9, 8.0), so the same subsections can appear in several ruptures. The parser
  skips the ``#`` lines that mark the branches and magnitude bins, so that information is
  dropped from ``mfd.ruptures()`` but is still in the original data.
- The system ruptures come from the 3.1-maint branch of the USGS nshm-alaska repository (commit
  f25fc33, not released as a tagged version at the time of writing). It corrects 3.0.1, where
  Fairweather (north) (parent 4039) is in the sections but in no rupture. All other model files
  are identical in 3.0.1 and 3.1-maint.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from functools import cache, cached_property
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj

from parserf_ak._tables import _with_rate_display
from parserf_ak._utils import (
    _dip_direction,
    _filter_branches,
    _join_sections,
    _parent_geometry,
    _parse_indices,
    _RuptureSet,
    _share_end_nodes,
    _subsection_geometry_3d,
)


class FaultModel(IntEnum):
    """Model identifiers with shorthand integer values.

    Attributes:
        NSHMP_2023_AK: USGS NSHM Alaska 2023, 3.1-maint branch (not a tagged
            release at the time of writing; the data differs from 3.0.1 only in the system
            ruptures).
    """

    NSHMP_2023_AK = 2023


_VERSION_MAP = {
    FaultModel.NSHMP_2023_AK: "nshm-alaska-3.1-maint",
}


def _raw_root(model: FaultModel) -> Path:
    return Path(__file__).parent / "data" / "RawData" / _VERSION_MAP[model]


def _derived_root(model: FaultModel) -> Path:
    return Path(__file__).parent / "data" / "DerivedData" / _VERSION_MAP[model]


class DeformationModel(StrEnum):
    """Deformation model of the crustal faults, fault system, and subduction interface.

    It sets the slip rates of crustal faults and system subsections, the rupture rates of the fault
    system, and the sections, magnitudes, and rates of the interface.

    Attributes:
        GEOLOGIC: Geologic deformation model.
        GEODETIC: Geodetic deformation model.
    """

    GEOLOGIC = "geologic"
    GEODETIC = "geodetic"


class Declustering(StrEnum):
    """Declustering method used to build a spatial PDF.

    Attributes:
        GK: Gardner and Knopoff (1974).
        NN: Nearest neighbor (Zaliapin and Ben-Zion, 2020).
        R85: Reasenberg (1985).
    """

    GK = "gk"
    NN = "nn"
    R85 = "r85"


class Smoothing(StrEnum):
    """Smoothing kernel used to build a spatial PDF.

    Attributes:
        ADAPTIVE: Adaptive kernel.
        FIXED: Fixed kernel.
    """

    ADAPTIVE = "adaptive"
    FIXED = "fixed"


@dataclass(frozen=True)
class _GridSpec:
    """What varies between the four grids: where the files are and how they are named.

    Args:
        folder: ``grid-data`` folder, relative to the model root.
        prefix: Token after ``pdf-ak-`` in the file names.
        mfd_map: MFD map file, relative to the model root.
        mfd_key: Key of this grid's MFD tree in the MFD map.
        uniform: True if there is one PDF file with no declustering or smoothing branches.
    """

    folder: str
    prefix: str
    mfd_map: str
    mfd_key: str
    uniform: bool = False


# Per-grid file locations: the only place folder and file naming appear.
_GRID_SPECS = {
    "crustal": _GridSpec(
        folder="active-crust/grid/grid-data",
        prefix="crustal",
        mfd_map="active-crust/grid/mfd-map.json",
        mfd_key="crustal-full",
    ),
    "slab": _GridSpec(
        folder="subduction/grid/grid-data",
        prefix="slab",
        mfd_map="subduction/grid/mfd-map.json",
        mfd_key="slab-full",
    ),
    "interface_lo_mag": _GridSpec(
        folder="subduction/grid/grid-data",
        prefix="interface",
        mfd_map="subduction/grid/mfd-map.json",
        mfd_key="interface-full-lo-mag",
    ),
    "interface_hi_mag": _GridSpec(
        folder="subduction/grid/grid-data",
        prefix="interface",
        mfd_map="subduction/grid/mfd-map.json",
        mfd_key="interface-full-hi-mag",
        uniform=True,
    ),
}


@cache
def _read_pdf(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _read_mfd_map(path: Path, *, key: str) -> pd.DataFrame:
    """One row per branch of the ``key`` tree in an MFD map file."""
    with open(path, encoding="utf-8") as f:
        tree = json.load(f)
    if key not in tree:
        raise KeyError(f"MFD tree {key!r} not found in {path}")

    records = [
        {"branch": record["id"], "weight": record["weight"], **record["value"]}
        for record in tree[key]
    ]
    table = pd.DataFrame(records).rename(columns={"mMin": "mmin", "mMax": "mmax", "Δm": "dm"})
    first = ["branch", "weight", "type", "a", "b", "mmin", "mmax", "dm"]
    # Parameters of only some MFD types (mc) come last
    return table[first + [column for column in table.columns if column not in first]]


def _branch_values(value: str | None, *, column: str, branches: type[StrEnum]) -> list[StrEnum]:
    """The branches picked by an optional argument; None picks all, in enum order."""
    if value is None:
        return list(branches)
    valid = [str(branch) for branch in branches]
    if value not in valid:
        raise ValueError(f"Unknown {column} {value!r}; valid values are {valid}")
    return [branches(value)]


@dataclass(frozen=True)
class GridView:
    """Grid nodes and MFD parameters of one gridded seismicity source.

    Not created directly: use the attributes of :class:`GridDataset`.
    """

    _model_root: Path
    _spec: _GridSpec

    def nodes(
        self,
        *,
        declustering: Declustering | str | None = None,
        smoothing: Smoothing | str | None = None,
    ) -> pd.DataFrame:
        """Grid nodes with their spatial PDF values; a new table on every call.

        Columns: ``declustering``, ``smoothing``, ``lon``, ``lat``, and ``pdf``, and one more that
        depends on the grid:

        - ``depth`` (slab and both interface grids): depth of the top of the slab at the node, in
          km. It is the depth of the point source.
        - ``mMax`` (crustal): magnitude limit at nodes on or within about 10 km of a crustal
          fault, to avoid double-counting with the fault sources. NaN at all other nodes.

        Rows are stacked by declustering (gk, nn, r85), then smoothing (adaptive, fixed), in data
        file order within each branch. Each branch has its own PDF, so do not add ``pdf`` across
        branches. Files are read on first use and cached.

        The interface hi-mag (M7-8) grid has one uniform PDF, so its table has no
        ``declustering`` or ``smoothing`` columns and it takes no arguments.

        Args:
            declustering: Keep one of "gk", "nn", "r85"; None keeps all.
            smoothing: Keep one of "adaptive", "fixed"; None keeps all.

        Raises:
            ValueError: If an argument value is unknown, or is given for the uniform grid.
        """
        spec = self._spec
        folder = self._model_root / spec.folder
        if spec.uniform:
            if declustering is not None or smoothing is not None:
                raise ValueError(
                    "This grid has one uniform PDF with no declustering or smoothing branches: "
                    "call nodes() with no arguments"
                )
            return _read_pdf(folder / f"pdf-ak-{spec.prefix}-uniform.csv").copy()

        branches = [
            (d, s)
            for d in _branch_values(declustering, column="declustering", branches=Declustering)
            for s in _branch_values(smoothing, column="smoothing", branches=Smoothing)
        ]
        tables = [_read_pdf(folder / f"pdf-ak-{spec.prefix}-{d}-{s}.csv") for d, s in branches]
        rows = [len(table) for table in tables]
        nodes = pd.concat(tables, ignore_index=True)
        nodes.insert(0, "declustering", np.repeat([str(d) for d, _ in branches], rows))
        nodes.insert(1, "smoothing", np.repeat([str(s) for _, s in branches], rows))
        return nodes

    @property
    def mfd(self) -> pd.DataFrame:
        """MFD parameters, one row per logic tree branch; a new table on every access.

        Columns: ``branch`` (USGS id), ``weight``, ``type`` (``GR``, ``GR_MMAX_GR``, or
        ``GR_TAPER``), ``a``, ``b``, ``mmin``, ``mmax``, ``dm``; the crustal grid also has ``mc``,
        NaN for the non-tapered type. Rows are in data file order.

        ``a`` is log10, incremental per 0.1 magnitude bin. ``weight`` is the MFD branch weight
        only (nothing for declustering or smoothing) and is not applied.
        """
        return _read_mfd_map(self._model_root / self._spec.mfd_map, key=self._spec.mfd_key)


@dataclass(frozen=True)
class GridDataset:
    """Data access layer for the gridded seismicity of an earthquake rupture forecast model.

    Does no calculations: grid nodes and MFD parameters are returned as found in the model files.

    Each grid has ``nodes()``, the spatial PDF, and ``mfd``, the MFD logic tree branches. In
    ``mfd``, ``a`` is log10, incremental per 0.1 magnitude bin, and ``weight`` is the MFD branch
    weight only (nothing for declustering or smoothing), which is not applied. The ``mMax`` of
    crustal ``nodes()`` is given by USGS for some nodes only.

    Args:
        model: The model version.

    Attributes:
        crustal: Crustal grid (6 MFD branches).
        slab: Intraslab grid (3 MFD branches).
        interface_lo_mag: Interface grid, M5-7 (3 MFD branches).
        interface_hi_mag: Interface grid, M7-8, with a single uniform PDF (3 MFD branches).

    Examples:
        >>> from parserf_ak import FaultModel, GridDataset
        >>> grids = GridDataset(FaultModel.NSHMP_2023_AK)
        >>> grids.crustal.nodes(declustering="gk", smoothing="adaptive")
        ...
        >>> grids.crustal.mfd
        ...
    """

    model: FaultModel

    @cached_property
    def _model_root(self) -> Path:
        return _raw_root(self.model)

    def _view(self, name: str) -> GridView:
        return GridView(self._model_root, _GRID_SPECS[name])

    @cached_property
    def crustal(self) -> GridView:
        return self._view("crustal")

    @cached_property
    def slab(self) -> GridView:
        return self._view("slab")

    @cached_property
    def interface_lo_mag(self) -> GridView:
        return self._view("interface_lo_mag")

    @cached_property
    def interface_hi_mag(self) -> GridView:
        return self._view("interface_hi_mag")


class _FaultSystemData:
    """``.data`` of system parents: the whole dataset (``ids`` None) or a selection."""

    def __init__(self, dataset: FaultSystemDataset, *, ids: list[int] | None = None) -> None:
        self._dataset = dataset
        self._ids = ids

    @property
    def subsections(self) -> gpd.GeoDataFrame:
        """One row per subsection, indexed by ``index``; a new copy on every access.

        Columns: ``name`` (arm name and number along the arm, e.g. ``"Denali West (51)"``, as in
        the GeoJSON), ``name2`` (parent fault name and number within the parent, e.g.
        ``"Denali (west) (0)"``), ``parent_id``, ``parent_name``, ``parent_name2``,
        ``upper_depth_km``, ``lower_depth_km``, ``dip``, ``dip_direction``, ``aseismicity``,
        ``slip_rate_mm_yr_geologic``, ``slip_rate_mm_yr_geodetic``, ``state``, ``geometry``
        (surface trace, EPSG:4326), ``length_km``, ``width_km``, and ``area_km2``.

        USGS used the slip rates to develop the rupture rates, but the two cannot be compared
        directly: a rupture's rate is not a subsection's slip rate.
        """
        table = self._dataset._subsections
        if self._ids is None:
            return table.copy()
        return table.loc[table["parent_id"].isin(self._ids)].copy()

    @property
    def parents(self) -> gpd.GeoDataFrame:
        """One row per parent fault (EPSG:4326); a new copy on every access.

        Columns: ``parent_id``, ``parent_name`` (the fault system arm), ``parent_name2`` (the
        parent fault), and ``geometry`` (merged surface trace, oriented by the right-hand rule).

        The whole dataset is in ``parent_id.csv`` order; a selection is in the order of its ids.
        """
        table = self._dataset._parents
        if self._ids is None:
            return table.copy()
        rows = pd.Index(table["parent_id"]).get_indexer(self._ids)
        return table.iloc[rows].reset_index(drop=True)


class _FaultSystemMfd:
    """``.mfd`` of system parents: the whole dataset (``ids`` None) or a selection."""

    def __init__(self, dataset: FaultSystemDataset, *, ids: list[int] | None = None) -> None:
        self._dataset = dataset
        self._ids = ids

    @cached_property
    def _rupture_set(self) -> _RuptureSet:
        if self._ids is None:
            return _RuptureSet(self._dataset)
        table = self._dataset._subsections
        indices = frozenset(table.index[table["parent_id"].isin(self._ids)])
        return _RuptureSet(self._dataset, indices=indices)

    def ruptures(
        self, *, deformation_model: DeformationModel | str | None = None
    ) -> gpd.GeoDataFrame:
        """Ruptures of the fault system, one row per rupture and deformation model (EPSG:4326).

        Columns: ``deformation_model``, ``rupture_id`` (0-based data row number in
        ``ruptures.csv``, not a USGS id), ``m``, ``rate`` (annual), ``depth``, ``dip``, ``width``,
        ``rake``, ``length_km``, ``area_km2``, ``contributions``, and ``geometry`` (merged surface
        traces). Rows are sorted by ``rupture_id``; each rupture has its geologic row, then its
        geodetic row.

        The 2 m rule is used only for ruptures whose exact traces do not join into one line: for
        those, subsection ends within 2 m of each other are one node, so the line can differ from
        the USGS coordinates by up to 2 m. ``data.subsections`` keeps the USGS coordinates.

        ``contributions`` is a list of ``(parent_id, area_pct)`` tuples for every parent the
        rupture touches (not only selected ones), summing to 100. ``rate`` is the full rupture
        rate; a parent's attributed rate is ``rate * area_pct / 100``.

        ``rate`` already includes the GR/characteristic and mMax branch weights, but not the
        deformation model weights (geologic 2/3, geodetic 1/3). With no argument both deformation
        models are returned, so do not add rates across them. Each ``ruptures.csv`` stacks six MFD
        branches, so the same subsections can appear in several ruptures.

        A selection has every rupture that includes any of its subsections, with all of the
        rupture.

        Args:
            deformation_model: Keep one deformation model; None keeps both.

        Raises:
            ValueError: If the deformation model is unknown.
        """
        return self._rupture_set.ruptures(deformation_model=deformation_model)


@dataclass(frozen=True)
class FaultSystemDataset:
    """Data access layer for the fault system of an earthquake rupture forecast model.

    The Denali-Fairweather fault system: subsections, parent faults, and ruptures. Both deformation
    models are included; they differ only in rupture rates and subsection slip rates. Rates and
    weights are described in ``mfd.ruptures()``.

    Args:
        model: The model version.

    Attributes:
        data: ``data.subsections`` and ``data.parents`` are the tables of subsections and parents.
        mfd: ``mfd.ruptures()`` is the table of all ruptures.

    Examples:
        >>> from parserf_ak import FaultModel, FaultSystemDataset
        >>> system = FaultSystemDataset(FaultModel.NSHMP_2023_AK)
        >>> system.get_parent_fault_ids(name="Denali West")
        [4001, 4002, 4003, 4004, 4005]
        >>> system.mfd.ruptures(deformation_model="geologic")
        ...
    """

    model: FaultModel

    @cached_property
    def data(self) -> _FaultSystemData:
        return _FaultSystemData(self)

    @cached_property
    def mfd(self) -> _FaultSystemMfd:
        return _FaultSystemMfd(self)

    def _system_path(self, deformation_model: DeformationModel) -> Path:
        return _raw_root(self.model) / "active-crust" / "system" / deformation_model.value

    @cached_property
    def _parent_names(self) -> pd.DataFrame:
        df = pd.read_csv(_derived_root(self.model) / "parent_id.csv")
        df = df.loc[df["source"] == "system", ["parent_id", "parent_name", "parent_name2"]]
        return df.reset_index(drop=True)

    def _read_sections(self, deformation_model: DeformationModel) -> gpd.GeoDataFrame:
        path = self._system_path(deformation_model) / "sections.geojson"
        df = gpd.read_file(path, use_arrow=True)
        if not df["index"].is_unique:
            raise ValueError(f"Duplicate subsection indices in {path}")
        return df.set_index("index").sort_index()

    @cached_property
    def _subsections(self) -> gpd.GeoDataFrame:
        """Subsections of both deformation models, indexed by subsection ``index``.

        The raw ``width`` column is dropped: it equals the computed ``width_km``.
        """
        geologic = self._read_sections(DeformationModel.GEOLOGIC)
        geodetic = self._read_sections(DeformationModel.GEODETIC)
        if not geologic.drop(columns="slip-rate").equals(geodetic.drop(columns="slip-rate")):
            raise ValueError(
                "Geologic and geodetic sections.geojson differ in more than slip-rate "
                f"in {self.model.name}"
            )

        geod = pyproj.Geod(ellps="WGS84")
        df = geologic.rename(
            columns={
                "parent-id": "parent_id",
                "upper-depth": "upper_depth_km",
                "lower-depth": "lower_depth_km",
                "dip-direction": "dip_direction",
                "slip-rate": "slip_rate_mm_yr_geologic",
            }
        ).drop(columns="width")
        df["slip_rate_mm_yr_geodetic"] = geodetic["slip-rate"]
        df["length_km"] = df["geometry"].apply(lambda g: geod.geometry_length(g) / 1000.0)
        df["width_km"] = (df["lower_depth_km"] - df["upper_depth_km"]) / np.sin(
            np.radians(df["dip"])
        )
        df["area_km2"] = df["length_km"] * df["width_km"]
        parents = self._parent_names.set_index("parent_id")
        df["parent_name"] = df["parent_id"].map(parents["parent_name"])
        df["parent_name2"] = df["parent_id"].map(parents["parent_name2"])
        position = df.groupby("parent_id").cumcount().astype(str)
        df["name2"] = df["parent_name2"] + " (" + position + ")"
        columns = [
            "name",
            "name2",
            "parent_id",
            "parent_name",
            "parent_name2",
            "upper_depth_km",
            "lower_depth_km",
            "dip",
            "dip_direction",
            "aseismicity",
            "slip_rate_mm_yr_geologic",
            "slip_rate_mm_yr_geodetic",
            "state",
            "geometry",
            "length_km",
            "width_km",
            "area_km2",
        ]
        return df[columns]

    @cached_property
    def _parents(self) -> gpd.GeoDataFrame:
        groups = dict(iter(self._subsections.groupby("parent_id")))
        names = self._parent_names.copy()
        traces = [_parent_geometry(groups[parent_id]) for parent_id in names["parent_id"]]
        return gpd.GeoDataFrame(names, geometry=traces, crs="EPSG:4326")

    @cached_property
    def _rupture_files(self) -> dict[str, pd.DataFrame]:
        """``ruptures.csv`` of each deformation model, verified to differ only in ``rate``."""
        files = {
            model.value: pd.read_csv(self._system_path(model) / "ruptures.csv", comment="#")
            for model in DeformationModel
        }
        first, *others = (df.drop(columns="rate") for df in files.values())
        if not all(first.equals(other) for other in others):
            raise ValueError(
                f"Geologic and geodetic ruptures.csv differ in more than rate in {self.model.name}"
            )
        return files

    @cached_property
    def _ruptures(self) -> pd.DataFrame:
        """What both deformation models share, indexed by rupture id (0-based data row number)."""
        df = self._rupture_files[DeformationModel.GEOLOGIC].drop(columns=["rate", "indices"])
        # This model has no zero-rate ruptures (0 of 51,514 in each file), so no filter is needed.
        indices = self._rupture_files[DeformationModel.GEOLOGIC]["indices"]
        df["parsed_indices"] = indices.apply(_parse_indices)
        return df

    @cached_property
    def _rates(self) -> dict[str, pd.Series]:
        """Rupture rates of each deformation model, indexed by rupture id."""
        return {name: df["rate"] for name, df in self._rupture_files.items()}

    @cached_property
    def _rupture_traces(self) -> gpd.GeoSeries:
        """Subsection traces with the 2 m shared end nodes.

        Used only for ruptures whose exact traces do not join into one line;
        ``data.subsections`` keeps the USGS coordinates.
        """
        return _share_end_nodes(
            self._subsections["geometry"],
            upper_depths_km=self._subsections["upper_depth_km"],
        )

    @cached_property
    def _subsection_footprints(self) -> gpd.GeoSeries:
        """Map-view footprint (dipping surface projected to lon/lat) per subsection.

        Built from the same dipping-surface geometry as ``FaultSubsectionData.geometry_3d`` (see
        ``_subsection_geometry_3d``), but reduced to a 2D footprint for spatial-distance queries:
        for a dipping fault, the footprint extends down-dip from the surface trace, so a site over
        the hanging wall (but away from the trace) can still be directly over the fault.
        """
        geoms = self._subsections.apply(_subsection_geometry_3d, axis=1)
        return gpd.GeoSeries(geoms, index=self._subsections.index, crs="EPSG:4326")

    def _validate_index(self, index: int) -> None:
        """Raise ValueError if index is not a valid subsection index.

        Args:
            index: The subsection index to validate.

        Raises:
            ValueError: If the index is not found in the dataset.
        """
        if index not in self._subsections.index:
            raise ValueError(f"No subsection with index {index} in {self.model.name}")

    def _validate_parent_id(self, parent_id: int) -> None:
        """Raise ValueError if parent_id is not a valid parent fault ID.

        Args:
            parent_id: The parent fault ID to validate.

        Raises:
            ValueError: If the parent_id is not found in the dataset.
        """
        if parent_id not in self._parent_names["parent_id"].values:
            raise ValueError(f"No parent fault with id {parent_id} in {self.model.name}")

    def get_parent_fault_id(self, *, name2: str) -> int:
        """Return the integer parent fault ID for a given parent fault name.

        Args:
            name2: The parent fault name (e.g., "Denali (Boss Creek)").

        Returns:
            The integer parent fault ID.

        Raises:
            ValueError: If the parent fault name is not found in the dataset.
        """
        names = self._parent_names
        match = names.loc[names["parent_name2"] == name2, "parent_id"]
        if match.empty:
            raise ValueError(f"No parent fault with name2 '{name2}' in {self.model.name}")
        return int(match.iloc[0])

    def get_parent_fault_ids(
        self, *, name: str | None = None, name2: str | None = None
    ) -> list[int]:
        """Return the parent fault IDs for an arm name or a parent fault name.

        Exactly one of ``name`` and ``name2`` is required.

        Args:
            name: The arm name (e.g., "Denali West"), which gives the IDs of all its parents,
                west to east.
            name2: The parent fault name (e.g., "Denali (Boss Creek)"), which gives one ID.

        Returns:
            List of integer parent fault IDs.

        Raises:
            ValueError: If both or neither argument is given, or if there is no match.
        """
        if (name is None) == (name2 is None):
            raise ValueError("Give exactly one of name and name2")
        column, value = ("parent_name", name) if name is not None else ("parent_name2", name2)
        names = self._parent_names
        match = names.loc[names[column] == value, "parent_id"]
        if match.empty:
            raise ValueError(f"No parent fault with {column} '{value}' in {self.model.name}")
        return [int(pid) for pid in match]


class _CrustalFaultsData:
    """``.data`` of a set of crustal faults: the whole dataset (``ids`` None) or a selection."""

    def __init__(self, dataset: CrustalFaultDataset, *, ids: list[int] | None = None) -> None:
        self._dataset = dataset
        self._ids = ids

    @property
    def faults(self) -> gpd.GeoDataFrame:
        """One row per fault (EPSG:4326); a new copy on every access.

        Columns: ``id``, ``name``, ``dip``, ``rake``, ``upper_depth_km``, ``lower_depth_km``,
        ``length_km``, ``dip_direction``, ``width_km``, ``area_km2``, ``geometry`` (surface trace),
        and ``geometry_3d`` (dipping surface). ``dip_direction``, ``width_km``, and ``area_km2``
        are computed, not USGS values. Slip rates depend on the deformation model and are in the
        MFD tables.

        The whole dataset is in USGS data file order; a selection is in the order of its ids.
        """
        slip_rates = [f"slip_rate_mm_yr_{model}" for model in DeformationModel]
        table = self._dataset._faults.drop(columns=slip_rates)
        if self._ids is None:
            return table
        rows = pd.Index(table["id"]).get_indexer(self._ids)
        return table.iloc[rows].reset_index(drop=True)


class _CrustalFaultsMfd:
    """``.mfd`` of a set of crustal faults: the whole dataset (``ids`` None) or a selection."""

    def __init__(self, dataset: CrustalFaultDataset, *, ids: list[int] | None = None) -> None:
        self._dataset = dataset
        self._ids = ids

    def characteristic(
        self, *, deformation_model: DeformationModel | str | None = None
    ) -> pd.DataFrame:
        """Characteristic magnitude branches.

        Columns: ``id``, ``name``, ``deformation_model``, ``slip_rate`` (mm/yr), ``mag_id``,
        ``m``, ``sig_m``, ``n_sig``, ``wt_mfd``, ``wt_mag``. Faults are in USGS data file
        order, and each fault has its geologic rows, then its geodetic rows. Only ``slip_rate``
        differs between the two.

        Args:
            deformation_model: Keep one deformation model; None keeps both.

        Raises:
            ValueError: If the deformation model is unknown.
        """
        return self._table(self._dataset._characteristic, deformation_model=deformation_model)

    def gr(self, *, deformation_model: DeformationModel | str | None = None) -> pd.DataFrame:
        """Gutenberg-Richter branches.

        Columns: ``id``, ``name``, ``deformation_model``, ``slip_rate`` (mm/yr), ``mag_id``,
        ``mmin``, ``mmax``, ``b``, ``dm``, ``wt_mfd``, ``wt_mag``. Faults with no GR branch
        (M <= 6.5) have no rows. Row order is as in :meth:`characteristic`.

        Args:
            deformation_model: Keep one deformation model; None keeps both.

        Raises:
            ValueError: If the deformation model is unknown.
        """
        return self._table(self._dataset._gr, deformation_model=deformation_model)

    def _table(
        self, full: pd.DataFrame, *, deformation_model: DeformationModel | str | None
    ) -> pd.DataFrame:
        table = full if self._ids is None else full.loc[full["id"].isin(self._ids)]
        return _filter_branches(table, reference=full, deformation_model=deformation_model)


@dataclass(frozen=True)
class CrustalFaultDataset:
    """Data access layer for the crustal faults of an earthquake rupture forecast model.

    These are the faults with no fault-to-fault connectivity. Both deformation models are included;
    for these faults they differ only in slip rate. The MFD weights ``wt_mfd`` and ``wt_mag`` are
    listed but not applied.

    Args:
        model: The model version.

    Attributes:
        data: ``data.faults`` is the table of faults.
        mfd: ``mfd.characteristic()`` and ``mfd.gr()`` are the MFD tables of all faults.

    Examples:
        >>> from parserf_ak import CrustalFaultDataset, FaultModel
        >>> faults = CrustalFaultDataset(FaultModel.NSHMP_2023_AK)
        >>> faults.get_fault_ids(name="Castle Mountain")
        [4262]
        >>> faults.mfd.gr()
        ...
    """

    model: FaultModel

    @cached_property
    def data(self) -> _CrustalFaultsData:
        return _CrustalFaultsData(self)

    @cached_property
    def mfd(self) -> _CrustalFaultsMfd:
        return _CrustalFaultsMfd(self)

    @cached_property
    def _faults(self) -> gpd.GeoDataFrame:
        root = _derived_root(self.model)
        df = pd.read_csv(root / "faults_crustal_data.csv")
        traces = gpd.read_file(root / "faults_crustal.geojson", fid_as_index=True).geometry
        gdf = gpd.GeoDataFrame(df, geometry=traces.loc[df["id"]].to_numpy(), crs=traces.crs)
        gdf["dip_direction"] = gdf.geometry.apply(_dip_direction)
        gdf["width_km"] = (gdf["lower_depth_km"] - gdf["upper_depth_km"]) / np.sin(
            np.radians(gdf["dip"])
        )
        gdf["area_km2"] = gdf["length_km"] * gdf["width_km"]
        surfaces = gpd.GeoSeries(gdf.apply(_subsection_geometry_3d, axis=1), crs=traces.crs)
        columns = [*df.columns, "dip_direction", "width_km", "area_km2"]
        gdf["geometry_3d"] = surfaces
        return gdf[[*columns, "geometry", "geometry_3d"]]

    @cached_property
    def _footprints(self) -> gpd.GeoSeries:
        """Map-view footprint of each fault's dipping surface, indexed by id."""
        return self._faults.set_index("id")["geometry_3d"].force_2d()

    @cached_property
    def _characteristic(self) -> pd.DataFrame:
        return self._read_mfd("faults_crustal_characteristic.csv")

    @cached_property
    def _gr(self) -> pd.DataFrame:
        return self._read_mfd("faults_crustal_gr.csv")

    def _read_mfd(self, filename: str) -> pd.DataFrame:
        """Read an MFD file and repeat each fault's rows per deformation model, with slip rate."""
        df = pd.read_csv(_derived_root(self.model) / filename)
        slip_rates = self._faults.set_index("id")
        frames = []
        for deformation_model in DeformationModel:
            frame = df.copy()
            position = frame.columns.get_loc("name") + 1
            frame.insert(position, "deformation_model", deformation_model.value)
            frame.insert(
                position + 1,
                "slip_rate",
                frame["id"].map(slip_rates[f"slip_rate_mm_yr_{deformation_model}"]),
            )
            frames.append(frame)
        table = pd.concat(frames, ignore_index=True)
        # Keep each fault's rows together, with faults in file order
        file_order = pd.Series(pd.factorize(table["id"])[0]).sort_values(kind="stable").index
        return table.loc[file_order].reset_index(drop=True)

    def _validate_id(self, fault_id: int) -> None:
        """Raise ValueError if fault_id is not a crustal fault id."""
        if fault_id not in self._faults["id"].values:
            raise ValueError(f"No crustal fault with id {fault_id} in {self.model.name}")

    def get_fault_ids(self, *, name: str) -> list[int]:
        """Return the fault ids for a fault name.

        Args:
            name: The fault name (e.g., "Castle Mountain").

        Returns:
            List of integer fault ids.

        Raises:
            ValueError: If the name is not found in the dataset.
        """
        match = self._faults.loc[self._faults["name"] == name, "id"]
        if match.empty:
            raise ValueError(f"No crustal fault with name '{name}' in {self.model.name}")
        return [int(fault_id) for fault_id in match]


class _InterfaceData:
    """``.data`` of interface sections: the whole dataset (``ids`` None) or a selection."""

    def __init__(self, dataset: InterfaceDataset, *, ids: list[int] | None = None) -> None:
        self._dataset = dataset
        self._ids = ids

    @property
    def sections(self) -> gpd.GeoDataFrame:
        """One row per section (EPSG:4326); a new copy on every access.

        Columns: ``id``, ``name``, ``name2``, ``deformation_model``, ``seismogenic_zone``,
        ``upper_depth_km``, ``lower_depth_km``, ``geometry`` (upper edge, LineString Z), and
        ``geometry_3d`` (surface, Polygon Z). z is depth in km, positive down. A depth is NaN
        where it varies along the section.

        The whole dataset is in order along the arc, from Yakataga to Komandorski, with the narrow,
        wide, and modeled rows of each section together. A selection is in the order of its ids.
        """
        table = self._dataset._sections
        if self._ids is None:
            # The data file has every section of one seismogenic zone, then the next
            by_section = pd.Series(pd.factorize(table["name"])[0]).sort_values(kind="stable").index
            return table.loc[by_section].reset_index(drop=True)
        rows = pd.Index(table["id"]).get_indexer(self._ids)
        return table.iloc[rows].reset_index(drop=True)


class _InterfaceMfd:
    """``.mfd`` of interface sections: the whole dataset (``ids`` None) or a selection."""

    def __init__(self, dataset: InterfaceDataset, *, ids: list[int] | None = None) -> None:
        self._dataset = dataset
        self._ids = ids

    def ruptures(
        self,
        *,
        segmentation: str | None = None,
        deformation_model: DeformationModel | str | None = None,
        seismogenic_zone: str | None = None,
    ) -> gpd.GeoDataFrame:
        """M8+ ruptures, one row per magnitude branch (EPSG:4326).

        Columns: ``segmentation``, ``deformation_model``, ``seismogenic_zone``, ``name``,
        ``name2``, ``ids`` (tuple of section ids), ``mag_id`` (M1-M4), ``m``, ``rate``,
        ``wt_mag``, ``geometry`` (upper edge, LineString Z), and ``geometry_3d`` (surface,
        Polygon Z). Rows are in data file order. A selection has every rupture that includes any
        of its sections, with the geometry of the whole rupture.

        ``1_seg``, ``2_seg``, and ``3_seg`` are alternative segmentations, not a count of sections
        rupturing together. Only ``wt_mag`` (0.25) is listed, and it is not applied to ``rate``.
        These weights are not in the table and not applied either:

        - segmentation: 1_seg 0.3334, 2_seg 0.3333, 3_seg 0.3333
        - deformation model: 1_seg geologic/geodetic 0.5/0.5; 2_seg and 3_seg geologic only
        - seismogenic zone: narrow/wide 0.5/0.5; modeled (geodetic) 1.0

        Narrow and wide have the same magnitudes and rates. M7-8 is not here: it is the interface
        hi-mag grid. See ``interface_README.md`` in the derived data.

        Args:
            segmentation: Keep one of "1_seg", "2_seg", "3_seg"; None keeps all.
            deformation_model: Keep one deformation model; None keeps both.
            seismogenic_zone: Keep one of "narrow", "wide", "modeled"; None keeps all.

        Raises:
            ValueError: If an argument value is unknown.
        """
        full = self._dataset._ruptures
        table = full
        if self._ids is not None:
            selected = set(self._ids)
            table = full.loc[full["ids"].map(lambda ids: not selected.isdisjoint(ids))]
        ruptures = _filter_branches(
            table,
            reference=full,
            segmentation=segmentation,
            deformation_model=deformation_model,
            seismogenic_zone=seismogenic_zone,
        )
        return _with_rate_display(ruptures)


@dataclass(frozen=True)
class InterfaceDataset:
    """Data access layer for the M8+ subduction interface of an earthquake rupture forecast model.

    Sections of the Aleutian Arc and the ruptures made of them. Both deformation models are
    included; geodetic sections (seismogenic zone "modeled") rupture alone, in ``1_seg`` only.
    ``1_seg``, ``2_seg``, and ``3_seg`` are alternative segmentations, not a count of sections
    rupturing together. Weights are described in ``mfd.ruptures()``.

    Args:
        model: The model version.

    Attributes:
        data: ``data.sections`` is the table of sections.
        mfd: ``mfd.ruptures()`` is the table of all ruptures.

    Examples:
        >>> from parserf_ak import FaultModel, InterfaceDataset
        >>> interface = InterfaceDataset(FaultModel.NSHMP_2023_AK)
        >>> interface.get_section_ids(name="Kenai")
        [4822, 4842, 4862]
        >>> interface.mfd.ruptures(segmentation="2_seg")
        ...
    """

    model: FaultModel

    @cached_property
    def data(self) -> _InterfaceData:
        return _InterfaceData(self)

    @cached_property
    def mfd(self) -> _InterfaceMfd:
        return _InterfaceMfd(self)

    @cached_property
    def _traces(self) -> gpd.GeoDataFrame:
        """Sections as in the file: indexed by id, with upper and lower traces."""
        path = _derived_root(self.model) / "interface_sections.geojson"
        return gpd.read_file(path, fid_as_index=True)

    @cached_property
    def _sections(self) -> gpd.GeoDataFrame:
        traces = self._traces
        df = pd.DataFrame(traces.drop(columns="geometry")).reset_index(drop=True)
        df.insert(0, "id", traces.index.to_numpy())
        return self._with_geometry(df, shapes=[_join_sections([t]) for t in traces.geometry])

    @cached_property
    def _ruptures(self) -> gpd.GeoDataFrame:
        path = _derived_root(self.model) / "interface_ruptures.csv"
        df = pd.read_csv(path, dtype={"ids": str})
        # "-" separates section ids; it is not a range
        df["ids"] = df["ids"].map(lambda text: tuple(int(part) for part in text.split("-")))
        traces = self._traces.geometry
        shapes = {ids: _join_sections([traces[i] for i in ids]) for ids in df["ids"].unique()}
        return self._with_geometry(df, shapes=[shapes[ids] for ids in df["ids"]])

    @staticmethod
    def _with_geometry(df: pd.DataFrame, *, shapes: list[tuple]) -> gpd.GeoDataFrame:
        """Add ``geometry`` and ``geometry_3d`` from one (upper edge, surface) pair per row."""
        edges, surfaces = zip(*shapes)
        # The 3D GeoJSON reads as EPSG:4979; the package tables are EPSG:4326
        gdf = gpd.GeoDataFrame(df, geometry=list(edges), crs="EPSG:4326")
        gdf["geometry_3d"] = gpd.GeoSeries(list(surfaces), crs="EPSG:4326")
        return gdf

    @cached_property
    def _footprints(self) -> gpd.GeoSeries:
        """Map-view footprint of each section, indexed by id."""
        return self._sections.set_index("id")["geometry_3d"].force_2d()

    def _validate_id(self, section_id: int) -> None:
        """Raise ValueError if section_id is not an interface section id."""
        if section_id not in self._sections["id"].values:
            raise ValueError(f"No interface section with id {section_id} in {self.model.name}")

    def get_section_ids(self, *, name: str | None = None, name2: str | None = None) -> list[int]:
        """Return the section ids for a section name.

        Exactly one of ``name`` and ``name2`` is required. These are section names, not the names
        of multi-section ruptures.

        Args:
            name: The group name (e.g., "Kenai"), which gives its narrow, wide, and modeled
                sections.
            name2: The section name (e.g., "Kenai (geologic, narrow)"), which gives one id.

        Returns:
            List of integer section ids.

        Raises:
            ValueError: If both or neither argument is given, or if there is no match.
        """
        if (name is None) == (name2 is None):
            raise ValueError("Give exactly one of name and name2")
        column, value = ("name", name) if name is not None else ("name2", name2)
        match = self._sections.loc[self._sections[column] == value, "id"]
        if match.empty:
            raise ValueError(f"No interface section with {column} '{value}' in {self.model.name}")
        return [int(section_id) for section_id in match]


@dataclass(frozen=True)
class ZoneDataset:
    """Data access layer for the crustal zones of an earthquake rupture forecast model.

    Five area sources (the USGS crustal shear zones), each a polygon with grid nodes and one
    Gutenberg-Richter (GR) MFD.

    ``a`` in :attr:`nodes` is the log10 of the USGS CSV ``rate`` column. It is incremental per 0.1
    magnitude bin: the annual rate of a node in the bin centered on M is ``10**(a - b * M)``.

    The tables have no weights. In the USGS model, Coast Shear Zone, Pamplona, and Northern Alaska
    Range have a weight of 1/3 (no zone: 2/3), which is not applied here; Cook Inlet and Kodiak
    Shelf have full weight. Per Powers et al. (2024), the Coast Shear Zone complements the
    geodetic fault slip rates, Pamplona and Northern Alaska Range are a geodetic alternative to
    the geologic fault modeling, and Cook Inlet and Kodiak Shelf replace poorly constrained faults
    in both deformation models.

    Args:
        model: The model version.

    Examples:
        >>> from parserf_ak import FaultModel, ZoneDataset
        >>> zones = ZoneDataset(FaultModel.NSHMP_2023_AK)
        >>> zones.get_zone_ids(name="Cook Inlet")
        [4602]
        >>> zones.nodes
        ...
    """

    model: FaultModel

    @property
    def polygons(self) -> gpd.GeoDataFrame:
        """One row per zone (EPSG:4326); a new copy on every access.

        Columns: ``id``, ``name``, ``strike`` (degrees), ``style`` (focal mechanism), and
        ``geometry`` (Polygon).
        """
        return self._polygon_rows(ids=None)

    @property
    def mfd(self) -> pd.DataFrame:
        """MFD parameters (GR), one row per zone; a new table on every access.

        Columns: ``id``, ``name``, ``b``, ``mmin``, ``mmax``, ``dm``. The a-value varies by node
        and is in :attr:`nodes`. The zone weights of 1/3 are not applied (see the class notes).
        """
        return self._table_rows(self._mfd, ids=None)

    @property
    def nodes(self) -> pd.DataFrame:
        """Grid nodes of all zones, in data file order; a new table on every access.

        Columns: ``id``, ``name``, ``lon``, ``lat``, ``a``. ``a`` is log10, incremental per 0.1
        magnitude bin. The zone weights of 1/3 are not applied (see the class notes).
        """
        return self._table_rows(self._nodes, ids=None)

    def get_zone_ids(self, *, name: str) -> list[int]:
        """Return the zone ids for a zone name.

        Args:
            name: The zone name (e.g., "Cook Inlet").

        Returns:
            List of integer zone ids.

        Raises:
            ValueError: If the name is not found in the dataset.
        """
        match = self._polygons.loc[self._polygons["name"] == name, "id"]
        if match.empty:
            raise ValueError(f"No zone with name '{name}' in {self.model.name}")
        return [int(zone_id) for zone_id in match]

    @cached_property
    def _polygons(self) -> gpd.GeoDataFrame:
        path = _derived_root(self.model) / "zones_crustal.geojson"
        gdf = gpd.read_file(path, fid_as_index=True)
        ids = gdf.index.to_numpy()
        gdf = gdf.reset_index(drop=True)
        gdf.insert(0, "id", ids)
        return gdf[["id", "name", "strike", "style", "geometry"]]

    @cached_property
    def _mfd(self) -> pd.DataFrame:
        return pd.read_csv(_derived_root(self.model) / "zones_crustal_gr.csv")

    @cached_property
    def _nodes(self) -> pd.DataFrame:
        path = _derived_root(self.model) / "zones_crustal_nodes.csv"
        return pd.read_csv(path, usecols=["id", "name", "lon", "lat", "a"])

    @cached_property
    def _footprints(self) -> gpd.GeoSeries:
        """Polygon of each zone, indexed by id."""
        return self._polygons.set_index("id")["geometry"]

    def _polygon_rows(self, *, ids: list[int] | None) -> gpd.GeoDataFrame:
        """Copy of the polygon rows of some zones, in the order of ``ids``; None gives all."""
        if ids is None:
            return self._polygons.copy()
        rows = pd.Index(self._polygons["id"]).get_indexer(ids)
        return self._polygons.iloc[rows].reset_index(drop=True)

    @staticmethod
    def _table_rows(table: pd.DataFrame, *, ids: list[int] | None) -> pd.DataFrame:
        """Copy of the rows of some zones, in data file order; None gives all."""
        if ids is None:
            return table.copy()
        return table.loc[table["id"].isin(ids)].reset_index(drop=True)

    def _validate_id(self, zone_id: int) -> None:
        """Raise ValueError if zone_id is not a zone id."""
        if zone_id not in self._polygons["id"].values:
            raise ValueError(f"No zone with id {zone_id} in {self.model.name}")
