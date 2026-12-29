"""Selection of gridded seismicity nodes, fault system parents, crustal faults, interface
sections, and crustal zones.
"""

from __future__ import annotations

from functools import cached_property

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj

from parserf_ak.models import (
    CrustalFaultDataset,
    DeformationModel,
    FaultSystemDataset,
    InterfaceDataset,
    ZoneDataset,
    _CrustalFaultsData,
    _CrustalFaultsMfd,
    _FaultSystemData,
    _FaultSystemMfd,
    _InterfaceData,
    _InterfaceMfd,
)


class GridSelection:
    """Scoped view of a gridded seismicity PDF within a radius of a site.

    Filters a PDF table to nodes within a WGS84 geodesic distance of the given coordinate.

    Args:
        df: PDF table with ``lon`` and ``lat`` columns, e.g. from ``GridView.nodes()``.
        lat: Site latitude in decimal degrees.
        lon: Site longitude in decimal degrees.
        dist_km: Search radius in kilometers.

    Examples:
        >>> from parserf_ak import Declustering, FaultModel, GridDataset, Smoothing
        >>> from parserf_ak import GridSelection
        >>> grids = GridDataset(FaultModel.NSHMP_2023_AK)
        >>> nodes = grids.crustal.nodes(
        ...     declustering=Declustering.R85, smoothing=Smoothing.ADAPTIVE
        ... )
        >>> gs = GridSelection(nodes, lat=64.84, lon=-147.72, dist_km=200)
        >>> gs.grid
        ...
    """

    def __init__(self, df: pd.DataFrame, *, lat: float, lon: float, dist_km: float) -> None:
        self._df = df
        self._lat = lat
        self._lon = lon
        self._dist_km = dist_km

    @cached_property
    def grid(self) -> pd.DataFrame:
        """Nodes within the search radius, sorted by distance (nearest first).

        A copy of the input rows with an additional ``dist_km`` column holding the geodesic
        distance from the site to each node.
        """
        df = self._df
        geod = pyproj.Geod(ellps="WGS84")
        _, _, dist_m = geod.inv(
            np.full(len(df), self._lon),
            np.full(len(df), self._lat),
            df["lon"].values,
            df["lat"].values,
        )
        dist_km = dist_m / 1000.0
        mask = dist_km <= self._dist_km
        result = df.loc[mask].copy()
        result["dist_km"] = dist_km[mask]
        return result.sort_values("dist_km").reset_index(drop=True)


class _ParentSelectionMfd(_FaultSystemMfd):
    """``.mfd`` of a :class:`ParentSelection`."""

    def cumulative(self, *, deformation_model: DeformationModel | str) -> pd.DataFrame:
        """Cumulative MFD, N(M >= m), of the ruptures that include any selected parent.

        One curve for all the selected parents together: each rupture is counted once, however
        many of them it includes.

        Columns: ``deformation_model``, ``magnitude`` (the USGS magnitudes, ascending), and
        ``cumulative_rate`` (annual).

        ``cumulative_rate`` includes the GR/characteristic and mMax branch weights, but not the
        deformation model weights (geologic 2/3, geodetic 1/3). The table is empty if there are
        no ruptures.

        Args:
            deformation_model: "geologic" or "geodetic". Required, because rates cannot be added
                across deformation models.

        Raises:
            ValueError: If the deformation model is unknown.
        """
        return self._rupture_set.cumulative(deformation_model=deformation_model)


class ParentSelection:
    """Scoped view of a fault system dataset for a set of parent faults.

    Has the same tables as the dataset. ``data.parents`` is in the order of the ids.
    ``data.subsections`` has every subsection of the selected parents, and ``mfd.ruptures()`` every
    rupture that includes any of them, once per deformation model, both in whole-dataset order.
    ``mfd.cumulative()`` is the cumulative MFD of all the selected parents together.

    Args:
        system: The fault system dataset backing this view.
        parent_ids: Parent fault ids to include. Duplicates are removed, keeping first-occurrence
            order. An empty list gives empty tables.

    Raises:
        ValueError: If any parent fault id is not found in the dataset.

    Examples:
        >>> from parserf_ak import FaultModel, FaultSystemDataset
        >>> from parserf_ak import ParentSelection, get_parents_list
        >>> system = FaultSystemDataset(FaultModel.NSHMP_2023_AK)
        >>> pids = get_parents_list(system, lat=63.5, lon=-147.0, dist_km=50)
        >>> sel = ParentSelection(system, pids)
        >>> sel.data.parents
        ...
        >>> sel.mfd.ruptures()
        ...
        >>> sel.mfd.cumulative(deformation_model="geologic")
        ...
    """

    def __init__(self, system: FaultSystemDataset, parent_ids: list[int]) -> None:
        parent_ids = list(dict.fromkeys(parent_ids))
        for parent_id in parent_ids:
            system._validate_parent_id(parent_id)
        self._dataset = system
        self._parent_ids = parent_ids

    @property
    def parent_ids(self) -> list[int]:
        """Selected parent fault ids in their input order."""
        return list(self._parent_ids)

    @cached_property
    def data(self) -> _FaultSystemData:
        return _FaultSystemData(self._dataset, ids=self._parent_ids)

    @cached_property
    def mfd(self) -> _ParentSelectionMfd:
        return _ParentSelectionMfd(self._dataset, ids=self._parent_ids)


class CrustalFaultSelection:
    """Scoped view of a crustal fault dataset for a set of faults.

    Has the same tables as the dataset, for the selected faults only. ``data.faults`` is in the
    order of the ids; the MFD tables keep the order of the whole-dataset tables.

    Args:
        faults: The crustal fault dataset backing this view.
        ids: Fault ids to include. Duplicates are removed, keeping first-occurrence order. An
            empty list gives empty tables.

    Raises:
        ValueError: If any id is not found in the dataset.

    Examples:
        >>> from parserf_ak import CrustalFaultDataset, CrustalFaultSelection, FaultModel
        >>> faults = CrustalFaultDataset(FaultModel.NSHMP_2023_AK)
        >>> sel = CrustalFaultSelection(faults, [4200, 4262])
        >>> sel.data.faults
        ...
        >>> sel.mfd.gr()
        ...
    """

    def __init__(self, faults: CrustalFaultDataset, ids: list[int]) -> None:
        ids = list(dict.fromkeys(ids))
        for fault_id in ids:
            faults._validate_id(fault_id)
        self._dataset = faults
        self._ids = ids

    @property
    def ids(self) -> list[int]:
        """Selected fault ids in their input order."""
        return list(self._ids)

    @cached_property
    def data(self) -> _CrustalFaultsData:
        return _CrustalFaultsData(self._dataset, ids=self._ids)

    @cached_property
    def mfd(self) -> _CrustalFaultsMfd:
        return _CrustalFaultsMfd(self._dataset, ids=self._ids)


class InterfaceSelection:
    """Scoped view of an interface dataset for a set of sections.

    Has the same tables as the dataset. ``data.sections`` is in the order of the ids.
    ``mfd.ruptures()`` has every rupture that includes any selected section, once, in
    whole-dataset order and with all its sections.

    Args:
        interface: The interface dataset backing this view.
        ids: Section ids to include. Duplicates are removed, keeping first-occurrence order. An
            empty list gives empty tables.

    Raises:
        ValueError: If any id is not found in the dataset.

    Examples:
        >>> from parserf_ak import FaultModel, InterfaceDataset, InterfaceSelection
        >>> interface = InterfaceDataset(FaultModel.NSHMP_2023_AK)
        >>> sel = InterfaceSelection(interface, [4821, 4822])
        >>> sel.data.sections
        ...
        >>> sel.mfd.ruptures()
        ...
    """

    def __init__(self, interface: InterfaceDataset, ids: list[int]) -> None:
        ids = list(dict.fromkeys(ids))
        for section_id in ids:
            interface._validate_id(section_id)
        self._dataset = interface
        self._ids = ids

    @property
    def ids(self) -> list[int]:
        """Selected section ids in their input order."""
        return list(self._ids)

    @cached_property
    def data(self) -> _InterfaceData:
        return _InterfaceData(self._dataset, ids=self._ids)

    @cached_property
    def mfd(self) -> _InterfaceMfd:
        return _InterfaceMfd(self._dataset, ids=self._ids)


class ZoneSelection:
    """Scoped view of a zone dataset for a set of zones.

    Has the same tables as the dataset, for the selected zones only. ``polygons`` is in the order
    of the ids; ``mfd`` and ``nodes`` keep the order of the whole-dataset tables. All nodes of a
    selected zone are returned.

    Args:
        zones: The zone dataset backing this view.
        ids: Zone ids to include. Duplicates are removed, keeping first-occurrence order. An empty
            list gives empty tables.

    Raises:
        ValueError: If any id is not found in the dataset.

    Examples:
        >>> from parserf_ak import FaultModel, ZoneDataset, ZoneSelection
        >>> zones = ZoneDataset(FaultModel.NSHMP_2023_AK)
        >>> sel = ZoneSelection(zones, [4602, 4603])
        >>> sel.polygons
        ...
        >>> sel.nodes
        ...
    """

    def __init__(self, zones: ZoneDataset, ids: list[int]) -> None:
        ids = list(dict.fromkeys(ids))
        for zone_id in ids:
            zones._validate_id(zone_id)
        self._dataset = zones
        self._ids = ids

    @property
    def ids(self) -> list[int]:
        """Selected zone ids in their input order."""
        return list(self._ids)

    @property
    def polygons(self) -> gpd.GeoDataFrame:
        """One row per zone, with the columns of the dataset's ``polygons``."""
        return self._dataset._polygon_rows(ids=self._ids)

    @property
    def mfd(self) -> pd.DataFrame:
        """MFD parameters (GR), with the columns of the dataset's ``mfd``."""
        return self._dataset._table_rows(self._dataset._mfd, ids=self._ids)

    @property
    def nodes(self) -> pd.DataFrame:
        """Grid nodes, with the columns of the dataset's ``nodes``.

        ``a`` is log10, incremental per 0.1 magnitude bin. The 1/3 weight of Coast Shear Zone,
        Pamplona, and Northern Alaska Range is not applied.
        """
        return self._dataset._table_rows(self._dataset._nodes, ids=self._ids)
