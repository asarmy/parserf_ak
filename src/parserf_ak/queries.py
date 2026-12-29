"""Spatial and rupture query functions for the sources of a rupture forecast."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
from shapely.geometry import Point
from shapely.ops import nearest_points

from parserf_ak._near import _Near
from parserf_ak._utils import _footprint_distances_km, _RuptureSet
from parserf_ak.models import (
    CrustalFaultDataset,
    DeformationModel,
    FaultSystemDataset,
    GridDataset,
    InterfaceDataset,
    ZoneDataset,
)


def _distances_km(dataset: FaultSystemDataset, *, lat: float, lon: float) -> pd.Series:
    """Compute geodesic distance in km from a point to each subsection's footprint.

    Distance is measured to the subsection's map-view footprint (the dipping surface projected to
    the ground, via ``dataset._subsection_footprints``) rather than just its surface trace. For a
    dipping fault the footprint extends down-dip from the trace, so a site over the hanging wall —
    even far from the trace — is at distance 0. Vertical faults are unaffected: their footprint
    collapses onto the trace.

    Args:
        dataset: The fault system dataset to query.
        lat: Latitude in decimal degrees.
        lon: Longitude in decimal degrees.

    Returns:
        Series indexed by subsection index with distances in km.
    """
    point = Point(lon, lat)
    footprints = dataset._subsection_footprints
    nearest = footprints.apply(lambda geom: nearest_points(point, geom)[1])
    geod = pyproj.Geod(ellps="WGS84")
    _, _, dist_m = geod.inv(
        np.full(len(nearest), lon),
        np.full(len(nearest), lat),
        nearest.x.values,
        nearest.y.values,
    )
    return pd.Series(dist_m / 1000.0, index=footprints.index)


def _within_km(km: pd.Series, *, dist_km: float, kind: str = "stable") -> pd.Series:
    """The distances within dist_km, nearest first."""
    return km[km <= dist_km].sort_values(kind=kind)


def get_nearest_subsection_index(
    dataset: FaultSystemDataset,
    *,
    lat: float,
    lon: float,
) -> int:
    """Return the subsection index closest to a geographic coordinate.

    Distance is measured to each subsection's map-view footprint (the dipping surface projected to
    the ground), not just its surface trace — see :func:`_distances_km`. A coordinate over the
    hanging wall of a dipping fault can therefore resolve to that fault even far from its trace.

    Args:
        dataset: The fault system dataset to query.
        lat: Latitude in decimal degrees.
        lon: Longitude in decimal degrees.

    Returns:
        The integer index of the nearest fault subsection.
    """
    return int(_distances_km(dataset, lat=lat, lon=lon).idxmin())


def get_subsections_list(
    dataset: FaultSystemDataset,
    *,
    lat: float,
    lon: float,
    dist_km: float,
) -> list[int]:
    """Return subsection indices within a distance of a geographic coordinate.

    Distance is measured to each subsection's map-view footprint (the dipping surface projected to
    the ground), not just its surface trace — see :func:`_distances_km`. A coordinate over the
    hanging wall of a dipping fault is within range even far from its trace.

    Args:
        dataset: The fault system dataset to query.
        lat: Latitude in decimal degrees.
        lon: Longitude in decimal degrees.
        dist_km: Search radius in kilometers.

    Returns:
        List of subsection indices within dist_km, sorted by distance (nearest first).
    """
    return list(_subsections_within_km(dataset, lat=lat, lon=lon, dist_km=dist_km).index)


def _subsections_within_km(
    dataset: FaultSystemDataset, *, lat: float, lon: float, dist_km: float
) -> pd.Series:
    """Distance of each subsection within dist_km, nearest first."""
    km = _distances_km(dataset, lat=lat, lon=lon)
    return _within_km(km, dist_km=dist_km, kind="quicksort")


def _parent_distances_km(dataset: FaultSystemDataset, *, km: pd.Series) -> pd.Series:
    """Distance of each parent: that of its first subsection in ``km``, which is nearest first."""
    parent_ids = dataset._subsections["parent_id"].loc[km.index]
    first = ~parent_ids.duplicated().to_numpy()
    return pd.Series(km.to_numpy()[first], index=parent_ids.to_numpy()[first])


def get_parents_list(
    dataset: FaultSystemDataset,
    *,
    lat: float,
    lon: float,
    dist_km: float,
) -> list[int]:
    """Return parent fault IDs within a distance of a geographic coordinate.

    Distance is measured to each child subsection's map-view footprint (the dipping surface
    projected to the ground), not just its surface trace — see :func:`_distances_km`.

    Args:
        dataset: The fault system dataset to query.
        lat: Latitude in decimal degrees.
        lon: Longitude in decimal degrees.
        dist_km: Search radius in kilometers.

    Returns:
        List of unique parent fault IDs whose nearest child subsection is within dist_km, sorted by
        the distance of their closest child (nearest first).
    """
    km = _subsections_within_km(dataset, lat=lat, lon=lon, dist_km=dist_km)
    km = _parent_distances_km(dataset, km=km)
    return [int(parent_id) for parent_id in km.index]


def get_ruptures_near(
    dataset: FaultSystemDataset,
    *,
    lat: float,
    lon: float,
    dist_km: float,
    deformation_model: DeformationModel | str | None = None,
) -> gpd.GeoDataFrame:
    """Return enriched ruptures involving any subsection within a distance of a coordinate.

    Distance is measured to each subsection's map-view footprint (the dipping surface projected to
    the ground), not just its surface trace — see :func:`_distances_km`.

    Args:
        dataset: The fault system dataset to query.
        lat: Latitude in decimal degrees.
        lon: Longitude in decimal degrees.
        dist_km: Search radius in kilometers.
        deformation_model: Keep one deformation model; None keeps both.

    Returns:
        The same table as the dataset's ``mfd.ruptures()``. With no ``deformation_model`` both are
        returned, so do not add rates across them.

    Raises:
        ValueError: If the deformation model is unknown.
    """
    indices = get_subsections_list(dataset, lat=lat, lon=lon, dist_km=dist_km)
    rupture_set = _RuptureSet(dataset, indices=frozenset(indices))
    return rupture_set.ruptures(deformation_model=deformation_model)


def _crustal_fault_distances_km(
    faults: CrustalFaultDataset, *, lat: float, lon: float
) -> pd.Series:
    """Distance in km from a site to each crustal fault's map-view footprint, indexed by id."""
    return _footprint_distances_km(faults._footprints, lat=lat, lon=lon)


def get_crustal_faults_list(
    faults: CrustalFaultDataset,
    *,
    lat: float,
    lon: float,
    dist_km: float,
) -> list[int]:
    """Return crustal fault ids within a distance of a geographic coordinate.

    Distance is measured to each fault's map-view footprint (the dipping surface projected to the
    ground), so a coordinate over the hanging wall is at distance 0.

    Args:
        faults: The crustal fault dataset to query.
        lat: Latitude in decimal degrees.
        lon: Longitude in decimal degrees.
        dist_km: Search radius in kilometers.

    Returns:
        List of fault ids within dist_km, sorted by distance (nearest first).
    """
    km = _crustal_fault_distances_km(faults, lat=lat, lon=lon)
    return [int(fault_id) for fault_id in _within_km(km, dist_km=dist_km).index]


def _interface_section_distances_km(
    interface: InterfaceDataset, *, lat: float, lon: float
) -> pd.Series:
    """Distance in km from a site to each section's map-view footprint, indexed by id."""
    return _footprint_distances_km(interface._footprints, lat=lat, lon=lon)


def get_interface_sections_list(
    interface: InterfaceDataset,
    *,
    lat: float,
    lon: float,
    dist_km: float,
) -> list[int]:
    """Return interface section ids within a distance of a geographic coordinate.

    Distance is measured to each section's map-view footprint (between its upper and lower
    edges), so a coordinate above the interface is at distance 0.

    Args:
        interface: The interface dataset to query.
        lat: Latitude in decimal degrees.
        lon: Longitude in decimal degrees.
        dist_km: Search radius in kilometers.

    Returns:
        List of section ids within dist_km, sorted by distance (nearest first).
    """
    km = _interface_section_distances_km(interface, lat=lat, lon=lon)
    return [int(section_id) for section_id in _within_km(km, dist_km=dist_km).index]


def _zone_distances_km(zones: ZoneDataset, *, lat: float, lon: float) -> pd.Series:
    """Distance in km from a site to each zone polygon, indexed by id."""
    return _footprint_distances_km(zones._footprints, lat=lat, lon=lon)


def get_zones_list(
    zones: ZoneDataset,
    *,
    lat: float,
    lon: float,
    dist_km: float,
) -> list[int]:
    """Return zone ids within a distance of a geographic coordinate.

    Distance is measured to each zone polygon, so a coordinate inside a zone is at distance 0.

    Args:
        zones: The zone dataset to query.
        lat: Latitude in decimal degrees.
        lon: Longitude in decimal degrees.
        dist_km: Search radius in kilometers.

    Returns:
        List of zone ids within dist_km, sorted by distance (nearest first).
    """
    km = _zone_distances_km(zones, lat=lat, lon=lon)
    return [int(zone_id) for zone_id in _within_km(km, dist_km=dist_km).index]


def get_sources_near(
    datasets: list[
        CrustalFaultDataset | FaultSystemDataset | InterfaceDataset | ZoneDataset | GridDataset
    ],
    *,
    lat: float,
    lon: float,
    dist_km: float,
) -> _Near:
    """Return the sources within a distance of a geographic coordinate.

    Runs the same site search as the site-to-ids function of each source and gives:

    - ``near.crustal.faults`` (:class:`~parserf_ak.selection.CrustalFaultSelection`)
    - ``near.crustal.system``, with ``data.subsections``, ``data.parents``, ``mfd.ruptures()``, and
      ``parent_ids``
    - ``near.crustal.zones``, with ``polygons``, ``mfd``, ``nodes``, and ``ids``
    - ``near.interface.data`` and ``near.interface.mfd``, as of an
      :class:`~parserf_ak.selection.InterfaceSelection`
    - ``near.crustal.grid``, ``near.interface.grid_lo_mag``, ``near.interface.grid_hi_mag``, and
      ``near.slab``, each with ``nodes()`` and ``mfd``
    - ``near.summary()``

    Faults, parents, zones, and interface sections are listed nearest first. A source with none
    nearby has empty tables.

    ``near.crustal.system`` uses the subsections within the distance, and its ``mfd.ruptures()``
    has the same ruptures as :func:`get_ruptures_near`. Ruptures and parent traces are whole.
    Zone nodes and grid nodes are only those within the distance. Zone polygons and interface
    ruptures are whole.

    Args:
        datasets: Any of ``CrustalFaultDataset``, ``FaultSystemDataset``, ``InterfaceDataset``,
            ``ZoneDataset``, and ``GridDataset``, at most one of each, in any order.
        lat: Latitude in decimal degrees.
        lon: Longitude in decimal degrees.
        dist_km: Search radius in kilometers.

    Returns:
        The nearby sources. Asking it for a source whose dataset was not passed raises ValueError.

    Raises:
        TypeError: If an item of ``datasets`` is not one of the dataset classes.
        ValueError: If two datasets of the same class are given.

    Examples:
        >>> from parserf_ak import FaultModel, ZoneDataset, get_sources_near
        >>> zones = ZoneDataset(FaultModel.NSHMP_2023_AK)
        >>> near = get_sources_near([zones], lat=61.2, lon=-149.9, dist_km=200)
        >>> near.summary()
        ...
        >>> near.crustal.zones.nodes
        ...
    """
    # Distance functions of the sources that the system search and the grids do not cover
    footprint_searches = {
        CrustalFaultDataset: _crustal_fault_distances_km,
        InterfaceDataset: _interface_section_distances_km,
        ZoneDataset: _zone_distances_km,
    }
    dataset_classes = (
        CrustalFaultDataset,
        FaultSystemDataset,
        InterfaceDataset,
        ZoneDataset,
        GridDataset,
    )
    passed = {}
    for dataset in datasets:
        dataset_class = next((c for c in dataset_classes if isinstance(dataset, c)), None)
        if dataset_class is None:
            valid = ", ".join(c.__name__ for c in dataset_classes)
            raise TypeError(f"Not a dataset: {type(dataset).__name__}; give any of {valid}")
        if dataset_class in passed:
            raise ValueError(f"Give only one {dataset_class.__name__}")
        passed[dataset_class] = dataset

    distances = {}
    subsection_indices = frozenset()
    for dataset_class, dataset in passed.items():
        if dataset_class is FaultSystemDataset:
            km = _subsections_within_km(dataset, lat=lat, lon=lon, dist_km=dist_km)
            subsection_indices = frozenset(km.index)
            distances[dataset_class] = _parent_distances_km(dataset, km=km)
        elif dataset_class in footprint_searches:
            km = footprint_searches[dataset_class](dataset, lat=lat, lon=lon)
            distances[dataset_class] = _within_km(km, dist_km=dist_km)
    return _Near(
        datasets=passed,
        distances=distances,
        subsection_indices=subsection_indices,
        lat=lat,
        lon=lon,
        dist_km=dist_km,
    )
