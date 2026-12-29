"""Private classes of the result of :func:`~parserf_ak.queries.get_sources_near`.

A source whose dataset was not passed raises ValueError, not AttributeError, which ``hasattr`` and
``getattr`` would swallow. The members that can raise are plain properties, so that the REPL's tab
completion does not call them.
"""

from __future__ import annotations

from functools import cached_property

import geopandas as gpd
import pandas as pd

from parserf_ak._utils import _RuptureSet
from parserf_ak.models import (
    CrustalFaultDataset,
    Declustering,
    DeformationModel,
    FaultSystemDataset,
    GridDataset,
    GridView,
    InterfaceDataset,
    Smoothing,
    ZoneDataset,
    _InterfaceData,
    _InterfaceMfd,
)
from parserf_ak.selection import (
    CrustalFaultSelection,
    GridSelection,
    InterfaceSelection,
    ParentSelection,
    ZoneSelection,
)

_SUMMARY_DTYPES = {"tectonic": str, "source": str, "name": str, "dist_km": float}


def _require(source, *, path: str, dataset: type):
    """Return ``source``, or raise if it is None because its dataset was not passed."""
    if source is None:
        raise ValueError(
            f"near.{path} was not searched: include {dataset.__name__} in the datasets given to "
            "get_sources_near"
        )
    return source


def _summary_rows(names: pd.Series, km: pd.Series, *, tectonic: str, source: str) -> pd.DataFrame:
    """One summary row per name, at its closest distance.

    Args:
        names: Name of each source, indexed by id.
        km: Distance of each nearby source, indexed by id, nearest first.
        tectonic: Value of the ``tectonic`` column.
        source: Value of the ``source`` column.
    """
    nearest = km.groupby(names.loc[km.index].to_numpy(), sort=False).min()
    rows = pd.DataFrame({"name": nearest.index, "dist_km": nearest.to_numpy()})
    rows["tectonic"] = tectonic
    rows["source"] = source
    return rows[list(_SUMMARY_DTYPES)].astype(_SUMMARY_DTYPES)


class _NearGrid:
    """The part of one grid near a site."""

    def __init__(self, view: GridView, *, lat: float, lon: float, dist_km: float) -> None:
        self._view = view
        self._lat = lat
        self._lon = lon
        self._dist_km = dist_km

    def nodes(
        self,
        *,
        declustering: Declustering | str | None = None,
        smoothing: Smoothing | str | None = None,
    ) -> pd.DataFrame:
        """Grid nodes within the search radius, nearest first; a new table on every call.

        The columns of the grid's ``nodes()``, then ``dist_km``. With several branches picked,
        their rows are interleaved by distance.

        Args:
            declustering: Keep one of "gk", "nn", "r85"; None keeps all.
            smoothing: Keep one of "adaptive", "fixed"; None keeps all.

        Raises:
            ValueError: If an argument value is unknown, or is given for the uniform grid.
        """
        nodes = self._view.nodes(declustering=declustering, smoothing=smoothing)
        selection = GridSelection(nodes, lat=self._lat, lon=self._lon, dist_km=self._dist_km)
        return selection.grid

    @property
    def mfd(self) -> pd.DataFrame:
        """MFD parameters of the whole grid: the grid's own ``mfd``, unchanged."""
        return self._view.mfd


class _NearSystemData:
    """``near.crustal.system.data``."""

    def __init__(self, selection: ParentSelection, *, indices: frozenset[int]) -> None:
        self._selection = selection
        self._indices = indices

    @property
    def subsections(self) -> gpd.GeoDataFrame:
        """Subsections within the search radius; a new copy on every access.

        The columns, index, and order of the dataset's ``data.subsections``.
        """
        table = self._selection.data.subsections
        return table.loc[table.index.isin(self._indices)]

    @property
    def parents(self) -> gpd.GeoDataFrame:
        """Parents with a subsection within the search radius, nearest first; a new copy.

        The columns of the dataset's ``data.parents``. Each trace is whole, so it can extend past
        the search radius.
        """
        return self._selection.data.parents


class _NearSystemMfd:
    """``near.crustal.system.mfd``."""

    def __init__(self, dataset: FaultSystemDataset, *, indices: frozenset[int]) -> None:
        self._dataset = dataset
        self._indices = indices

    @cached_property
    def _rupture_set(self) -> _RuptureSet:
        return _RuptureSet(self._dataset, indices=self._indices)

    def ruptures(
        self, *, deformation_model: DeformationModel | str | None = None
    ) -> gpd.GeoDataFrame:
        """Every rupture that includes a nearby subsection, whole; a new table on every call.

        The same table as :func:`~parserf_ak.queries.get_ruptures_near`, with the columns of the
        dataset's ``mfd.ruptures()``. With no ``deformation_model`` both are returned, so do not
        add rates across them.

        Args:
            deformation_model: Keep one deformation model; None keeps both.

        Raises:
            ValueError: If the deformation model is unknown.
        """
        return self._rupture_set.ruptures(deformation_model=deformation_model)


class _NearSystem:
    """``near.crustal.system``: the fault system near a site."""

    def __init__(
        self, dataset: FaultSystemDataset, *, parent_ids: list[int], indices: frozenset[int]
    ) -> None:
        selection = ParentSelection(dataset, parent_ids)
        self._parent_ids = selection.parent_ids
        self.data = _NearSystemData(selection, indices=indices)
        self.mfd = _NearSystemMfd(dataset, indices=indices)

    @property
    def parent_ids(self) -> list[int]:
        """Parents with a subsection within the search radius, nearest first."""
        return list(self._parent_ids)


class _NearZones:
    """``near.crustal.zones``: the crustal zones near a site."""

    def __init__(
        self, selection: ZoneSelection, *, lat: float, lon: float, dist_km: float
    ) -> None:
        self._selection = selection
        self._lat = lat
        self._lon = lon
        self._dist_km = dist_km

    @property
    def ids(self) -> list[int]:
        """Zones within the search radius, nearest first."""
        return self._selection.ids

    @property
    def polygons(self) -> gpd.GeoDataFrame:
        """One row per nearby zone, with its whole polygon."""
        return self._selection.polygons

    @property
    def mfd(self) -> pd.DataFrame:
        """MFD parameters (GR) of the whole of each nearby zone."""
        return self._selection.mfd

    @property
    def nodes(self) -> pd.DataFrame:
        """Zone nodes within the search radius, in data file order; a new table on every access.

        The columns of the dataset's ``nodes``. A nearby zone with no node within the radius has
        no rows. ``a`` is log10, incremental per 0.1 magnitude bin. The 1/3 weight of Coast Shear
        Zone, Pamplona, and Northern Alaska Range is not applied.
        """
        nodes = self._selection.nodes
        # GridSelection sorts by distance: carry the row number to restore the file order
        numbered = nodes.assign(row=range(len(nodes)))
        selection = GridSelection(numbered, lat=self._lat, lon=self._lon, dist_km=self._dist_km)
        return selection.grid.sort_values("row", ignore_index=True)[list(nodes.columns)]


class _NearCrustal:
    """``near.crustal``: the crustal sources near a site."""

    def __init__(
        self,
        *,
        faults: CrustalFaultSelection | None,
        system: _NearSystem | None,
        zones: _NearZones | None,
        grid: _NearGrid | None,
    ) -> None:
        self._faults = faults
        self._system = system
        self._zones = zones
        self._grid = grid

    @property
    def faults(self) -> CrustalFaultSelection:
        """Crustal faults within the search radius, nearest first."""
        return _require(self._faults, path="crustal.faults", dataset=CrustalFaultDataset)

    @property
    def system(self) -> _NearSystem:
        """Fault system near the site: ``data``, ``mfd``, and ``parent_ids``.

        It uses the subsections within the search radius, so ``mfd.ruptures()`` has the same
        ruptures as :func:`~parserf_ak.queries.get_ruptures_near`. Ruptures and parent traces are
        whole.
        """
        return _require(self._system, path="crustal.system", dataset=FaultSystemDataset)

    @property
    def zones(self) -> _NearZones:
        """Zones within the search radius, nearest first: ``polygons``, ``mfd``, and ``nodes``.

        Polygons are whole. ``nodes`` has only the nodes within the search radius.
        """
        return _require(self._zones, path="crustal.zones", dataset=ZoneDataset)

    @property
    def grid(self) -> _NearGrid:
        """Crustal grid, with ``nodes()`` clipped to the search radius."""
        return _require(self._grid, path="crustal.grid", dataset=GridDataset)


class _NearInterface:
    """``near.interface``: the subduction interface sources near a site."""

    def __init__(
        self,
        *,
        sections: InterfaceSelection | None,
        grid_lo_mag: _NearGrid | None,
        grid_hi_mag: _NearGrid | None,
    ) -> None:
        self._sections = sections
        self._grid_lo_mag = grid_lo_mag
        self._grid_hi_mag = grid_hi_mag

    @property
    def data(self) -> _InterfaceData:
        """``data.sections``: sections within the search radius, nearest first."""
        return _require(self._sections, path="interface.data", dataset=InterfaceDataset).data

    @property
    def mfd(self) -> _InterfaceMfd:
        """``mfd.ruptures()``: every rupture that includes a nearby section, whole."""
        return _require(self._sections, path="interface.mfd", dataset=InterfaceDataset).mfd

    @property
    def grid_lo_mag(self) -> _NearGrid:
        """Interface grid M5-7, with ``nodes()`` clipped to the search radius."""
        return _require(self._grid_lo_mag, path="interface.grid_lo_mag", dataset=GridDataset)

    @property
    def grid_hi_mag(self) -> _NearGrid:
        """Interface grid M7-8, with ``nodes()`` clipped to the search radius."""
        return _require(self._grid_hi_mag, path="interface.grid_hi_mag", dataset=GridDataset)


class _Near:
    """The sources near a site. See :func:`~parserf_ak.queries.get_sources_near`.

    Args:
        datasets: The datasets that were passed, keyed by dataset class.
        distances: For each passed dataset except the grids, the distance in km of each source
            within ``dist_km``, indexed by id (parent id for the fault system), nearest first.
        lat: Site latitude in decimal degrees.
        lon: Site longitude in decimal degrees.
        dist_km: Search radius in kilometers.
        subsection_indices: Fault system subsections within ``dist_km``; empty if no
            ``FaultSystemDataset`` was passed.
    """

    def __init__(
        self,
        *,
        datasets: dict[type, object],
        distances: dict[type, pd.Series],
        subsection_indices: frozenset[int],
        lat: float,
        lon: float,
        dist_km: float,
    ) -> None:
        self._datasets = datasets
        self._distances = distances
        self._lat = lat
        self._lon = lon
        self._dist_km = dist_km

        ids = {
            dataset_class: [int(source_id) for source_id in km.index]
            for dataset_class, km in distances.items()
        }
        selections = {}
        for dataset_class, selection_class in (
            (CrustalFaultDataset, CrustalFaultSelection),
            (InterfaceDataset, InterfaceSelection),
            (ZoneDataset, ZoneSelection),
        ):
            if dataset_class in datasets:
                selections[dataset_class] = selection_class(
                    datasets[dataset_class], ids[dataset_class]
                )

        system = None
        if FaultSystemDataset in datasets:
            system = _NearSystem(
                datasets[FaultSystemDataset],
                parent_ids=ids[FaultSystemDataset],
                indices=subsection_indices,
            )
        zones = None
        if ZoneDataset in datasets:
            zones = _NearZones(selections[ZoneDataset], lat=lat, lon=lon, dist_km=dist_km)

        grids = {}
        if GridDataset in datasets:
            for name in ("crustal", "slab", "interface_lo_mag", "interface_hi_mag"):
                view = getattr(datasets[GridDataset], name)
                grids[name] = _NearGrid(view, lat=lat, lon=lon, dist_km=dist_km)

        self._crustal = _NearCrustal(
            faults=selections.get(CrustalFaultDataset),
            system=system,
            zones=zones,
            grid=grids.get("crustal"),
        )
        self._interface = _NearInterface(
            sections=selections.get(InterfaceDataset),
            grid_lo_mag=grids.get("interface_lo_mag"),
            grid_hi_mag=grids.get("interface_hi_mag"),
        )
        self._slab = grids.get("slab")

    def __repr__(self) -> str:
        lines = [f"Sources within {self._dist_km} km of lat={self._lat}, lon={self._lon}"]
        for path, dataset_class, unit in (
            ("crustal.faults", CrustalFaultDataset, "fault(s)"),
            ("crustal.system", FaultSystemDataset, "parent fault(s)"),
            ("crustal.zones", ZoneDataset, "zone(s)"),
            ("interface.data, interface.mfd", InterfaceDataset, "section(s)"),
        ):
            if dataset_class in self._datasets:
                found = f"{len(self._distances[dataset_class])} {unit}"
            else:
                found = f"no {dataset_class.__name__} passed"
            lines.append(f"  {path}: {found}")
        grids = "crustal.grid, interface.grid_lo_mag, interface.grid_hi_mag, slab"
        passed = "" if GridDataset in self._datasets else ": no GridDataset passed"
        lines.append(f"  {grids}{passed}")
        return "\n".join(lines)

    @property
    def crustal(self) -> _NearCrustal:
        """``faults``, ``system``, ``zones``, and ``grid``."""
        return self._crustal

    @property
    def interface(self) -> _NearInterface:
        """``data``, ``mfd``, ``grid_lo_mag``, and ``grid_hi_mag``."""
        return self._interface

    @property
    def slab(self) -> _NearGrid:
        """Intraslab grid, with ``nodes()`` clipped to the search radius."""
        return _require(self._slab, path="slab", dataset=GridDataset)

    def summary(self) -> pd.DataFrame:
        """Nearby sources by name; a new table on every call.

        Columns: ``tectonic`` ("crustal" or "interface"), ``source`` ("fault", "system", "zone", or
        "section"), ``name``, and ``dist_km``. Crustal rows come first, then interface, nearest
        first within each. Each fault system group (e.g. "Denali West") and interface group (e.g.
        "Kenai") appears once, at its closest distance. Grids are not listed, nor are sources
        whose dataset was not passed.
        """
        tables = [pd.DataFrame(columns=list(_SUMMARY_DTYPES)).astype(_SUMMARY_DTYPES)]
        if CrustalFaultDataset in self._datasets:
            names = self._datasets[CrustalFaultDataset]._faults.set_index("id")["name"]
            km = self._distances[CrustalFaultDataset]
            tables.append(_summary_rows(names, km, tectonic="crustal", source="fault"))
        if FaultSystemDataset in self._datasets:
            parents = self._datasets[FaultSystemDataset]._parent_names
            names = parents.set_index("parent_id")["parent_name"]
            km = self._distances[FaultSystemDataset]
            tables.append(_summary_rows(names, km, tectonic="crustal", source="system"))
        if ZoneDataset in self._datasets:
            names = self._datasets[ZoneDataset]._polygons.set_index("id")["name"]
            km = self._distances[ZoneDataset]
            tables.append(_summary_rows(names, km, tectonic="crustal", source="zone"))
        if InterfaceDataset in self._datasets:
            names = self._datasets[InterfaceDataset]._sections.set_index("id")["name"]
            km = self._distances[InterfaceDataset]
            tables.append(_summary_rows(names, km, tectonic="interface", source="section"))
        # "crustal" sorts before "interface"; a sort on two columns is stable
        return pd.concat(tables, ignore_index=True).sort_values(
            ["tectonic", "dist_km"], ignore_index=True
        )
