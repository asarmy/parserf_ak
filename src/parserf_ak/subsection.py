"""Fault subsection view objects for the fault system of a rupture forecast."""

from __future__ import annotations

from functools import cached_property

import geopandas as gpd
import pandas as pd

from parserf_ak._utils import _RuptureSet, _subsection_geometry_3d
from parserf_ak.models import DeformationModel, FaultModel, FaultSystemDataset


class FaultSubsectionData:
    """Dataset-backed view of a single subsection's local attributes.

    All values are read from the dataset's internal subsection cache; nothing is recomputed.

    Args:
        dataset: The fault system dataset backing this view.
        index: The subsection index within the fault model.

    Attributes:
        fault_model: The fault model enum value.
        index: Subsection index.
        name: Subsection name, numbered along its arm (e.g., "Denali West (51)").
        name2: Subsection name, numbered within its parent (e.g., "Denali (west) (0)").
        parent_id: Integer ID of the parent fault.
        parent_name: Name of the fault system arm that the parent belongs to.
        parent_name2: Name of the parent fault.
        upper_depth_km: Upper seismogenic depth in km.
        lower_depth_km: Lower seismogenic depth in km.
        dip: Fault dip angle in degrees.
        dip_direction: Dip direction in degrees.
        aseismicity: Aseismicity factor (0 to 1).
        slip_rate: Section slip rate in mm/yr for each deformation model. USGS used it to
            develop the rupture rates, but the two cannot be compared directly.
        geometry: Shapely LineString of the surface trace (EPSG:4326).
        geometry_3d: Shapely PolygonZ of the dipping fault surface (EPSG:4326).
        length_km: Geodesic length of the surface trace in km.
        width_km: Down-dip width in km.
        area_km2: Fault area in km².
    """

    def __init__(self, dataset: FaultSystemDataset, *, index: int) -> None:
        dataset._validate_index(index)
        self._dataset = dataset
        self._index = index
        self._row = dataset._subsections.loc[index]

    @property
    def fault_model(self) -> FaultModel:
        """The fault model enum value."""
        return self._dataset.model

    @property
    def index(self) -> int:
        """Subsection index."""
        return self._index

    @property
    def name(self) -> str:
        """Subsection name, numbered along its arm (e.g., "Denali West (51)")."""
        return self._row["name"]  # type: ignore

    @property
    def name2(self) -> str:
        """Subsection name, numbered within its parent (e.g., "Denali (west) (0)")."""
        return self._row["name2"]  # type: ignore

    @property
    def parent_id(self) -> int:
        """Integer ID of the parent fault."""
        return self._row["parent_id"]  # type: ignore

    @property
    def parent_name(self) -> str:
        """Name of the fault system arm that the parent belongs to."""
        return self._row["parent_name"]  # type: ignore

    @property
    def parent_name2(self) -> str:
        """Name of the parent fault."""
        return self._row["parent_name2"]  # type: ignore

    @property
    def upper_depth_km(self) -> float:
        """Upper seismogenic depth in km."""
        return self._row["upper_depth_km"]  # type: ignore

    @property
    def lower_depth_km(self) -> float:
        """Lower seismogenic depth in km."""
        return self._row["lower_depth_km"]  # type: ignore

    @property
    def dip(self) -> float:
        """Fault dip angle in degrees."""
        return self._row["dip"]  # type: ignore

    @property
    def dip_direction(self) -> float:
        """Dip direction in degrees."""
        return self._row["dip_direction"]  # type: ignore

    @property
    def aseismicity(self) -> float:
        """Aseismicity factor (0 to 1)."""
        return self._row["aseismicity"]  # type: ignore

    @property
    def slip_rate(self) -> dict[str, float]:
        """Section slip rate in mm/yr per deformation model; not comparable to rupture rates."""
        return {
            model.value: float(self._row[f"slip_rate_mm_yr_{model}"]) for model in DeformationModel
        }

    @property
    def geometry(self):
        """Shapely LineString of the surface trace (EPSG:4326)."""
        return self._row["geometry"]

    @cached_property
    def geometry_3d(self):
        """Shapely PolygonZ of the dipping fault surface (EPSG:4326).

        The surface trace is hung down-dip to its lower seismogenic depth: each trace vertex forms
        the top edge at ``upper_depth_km``, offset down-dip (geodesically, along ``dip_direction``)
        and dropped to ``lower_depth_km`` for the bottom edge. Coordinates are
        ``(lon, lat, depth_km)`` with depth positive-down.

        The surface is generally non-planar (the trace may bend), so Shapely's 2D ``.area`` and
        ``.length`` are not meaningful on it; use ``area_km2`` and ``length_km`` instead.

        Returns:
            Shapely PolygonZ of the dipping surface (EPSG:4326).
        """
        return _subsection_geometry_3d(self._row)

    @property
    def length_km(self) -> float:
        """Geodesic length of the surface trace in kilometers."""
        return self._row["length_km"]  # type: ignore

    @property
    def width_km(self) -> float:
        """Down-dip width in kilometers."""
        return self._row["width_km"]  # type: ignore

    @property
    def area_km2(self) -> float:
        """Area in square kilometers (length times width)."""
        return self._row["area_km2"]  # type: ignore


class FaultSubsectionMfd:
    """Dataset-backed view of the ruptures a single subsection takes part in.

    Args:
        dataset: The fault system dataset backing this view.
        index: The subsection index within the fault model.
    """

    def __init__(self, dataset: FaultSystemDataset, *, index: int) -> None:
        dataset._validate_index(index)
        self._dataset = dataset
        self._index = index
        self._rupture_set = _RuptureSet(dataset, indices=frozenset({index}))

    def ruptures(
        self, *, deformation_model: DeformationModel | str | None = None
    ) -> gpd.GeoDataFrame:
        """Every rupture that includes this subsection (EPSG:4326).

        Columns are as in the dataset's ``mfd.ruptures()``. ``rate`` is the full rupture rate,
        with the GR/characteristic and mMax branch weights but not the deformation model weights
        (geologic 2/3, geodetic 1/3). With no argument both deformation models are returned, so do
        not add rates across them. Each ``ruptures.csv`` stacks six MFD branches, so the same
        subsections can appear in several ruptures.

        Args:
            deformation_model: Keep one deformation model; None keeps both.

        Raises:
            ValueError: If the deformation model is unknown.
        """
        return self._rupture_set.ruptures(deformation_model=deformation_model)

    def cumulative(self, *, deformation_model: DeformationModel | str) -> pd.DataFrame:
        """Cumulative MFD, N(M >= m), of the ruptures that include this subsection.

        Columns: ``deformation_model``, ``index``, ``name``, ``name2``, ``parent_id``,
        ``magnitude`` (the USGS magnitudes, ascending), and ``cumulative_rate`` (annual).

        ``cumulative_rate`` includes the GR/characteristic and mMax branch weights, but not the
        deformation model weights (geologic 2/3, geodetic 1/3). The table is empty if there are
        no ruptures.

        Args:
            deformation_model: "geologic" or "geodetic". Required, because rates cannot be added
                across deformation models.

        Raises:
            ValueError: If the deformation model is unknown.
        """
        row = self._dataset._subsections.loc[self._index]
        labels = {
            "index": int(self._index),
            "name": row["name"],
            "name2": row["name2"],
            "parent_id": int(row["parent_id"]),
        }
        return self._rupture_set.cumulative(deformation_model=deformation_model, labels=labels)


class FaultSubsection:
    """Thin facade over a single fault subsection.

    Validates that the subsection index exists in the dataset, then exposes ``.data`` for
    subsection-local attributes and ``.mfd`` for the ruptures.

    Args:
        dataset: The fault system dataset backing this view.
        index: The subsection index within the fault model.

    Raises:
        ValueError: If the subsection index is not found in the dataset.

    Examples:
        >>> from parserf_ak import FaultModel, FaultSubsection, FaultSystemDataset
        >>> system = FaultSystemDataset(FaultModel.NSHMP_2023_AK)
        >>> sub = FaultSubsection(system, index=0)
        >>> sub.data.name
        'Denali West (0)'
        >>> sub.data.length_km  # geodesic length in km
        4.0...
        >>> sub.mfd.ruptures(deformation_model="geologic")
        ...
        >>> sub.mfd.cumulative(deformation_model="geologic")
        ...
    """

    def __init__(self, dataset: FaultSystemDataset, *, index: int) -> None:
        dataset._validate_index(index)
        self._dataset = dataset
        self._index = index
        self._name = dataset._subsections.loc[index, "name"]

    @property
    def index(self) -> int:
        """Subsection index."""
        return self._index

    def __repr__(self) -> str:
        return (
            f"FaultSubsection(fault_model={self._dataset.model.name}, "
            f"index={self.index}, name='{self._name}')"
        )

    @cached_property
    def data(self) -> FaultSubsectionData:
        """Subsection-local attributes and geometry."""
        return FaultSubsectionData(self._dataset, index=self.index)

    @cached_property
    def mfd(self) -> FaultSubsectionMfd:
        """Ruptures."""
        return FaultSubsectionMfd(self._dataset, index=self.index)
