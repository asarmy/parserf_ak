"""Parent fault view objects for the fault system of a rupture forecast."""

from __future__ import annotations

from functools import cached_property

import geopandas as gpd
import pandas as pd

from parserf_ak._utils import (
    _parent_geometry,
    _parent_geometry_3d,
)
from parserf_ak.models import (
    DeformationModel,
    FaultModel,
    FaultSystemDataset,
    _FaultSystemData,
    _FaultSystemMfd,
)


class ParentFaultData:
    """Dataset-backed view of the subsection attributes of a parent fault or a fault system arm.

    Args:
        dataset: The fault system dataset backing this view.
        parent_ids: Integer IDs of the parent faults: one for a single parent, several for an arm.

    Attributes:
        fault_model: The fault model enum value.
        parent_ids: Integer IDs of the parent faults.
        name: Name of the fault system arm.
        name2: Parent fault name, or None if there are several parents (an arm).
        subsections: Table of all child subsections.
        geometry: Merged, right-hand-rule oriented surface trace (Shapely LineString).
        geometry_3d: Merged dipping fault surface (Shapely PolygonZ).
    """

    def __init__(self, dataset: FaultSystemDataset, *, parent_ids: list[int]) -> None:
        for parent_id in parent_ids:
            dataset._validate_parent_id(parent_id)
        self._dataset = dataset
        self._parent_ids = list(parent_ids)
        self._tables = _FaultSystemData(dataset, ids=self._parent_ids)
        table = dataset._subsections
        rows = table.loc[table["parent_id"].isin(self._parent_ids)]
        self._name = rows["parent_name"].iloc[0]
        self._name2 = rows["parent_name2"].iloc[0] if len(self._parent_ids) == 1 else None

    @property
    def fault_model(self) -> FaultModel:
        """The fault model enum value."""
        return self._dataset.model

    @property
    def parent_ids(self) -> list[int]:
        """Integer IDs of the parent faults."""
        return self._parent_ids

    @property
    def name(self) -> str:
        """Name of the fault system arm."""
        return self._name

    @property
    def name2(self) -> str | None:
        """Parent fault name, or None if there are several parents (an arm)."""
        return self._name2

    @property
    def subsections(self) -> gpd.GeoDataFrame:
        """All child subsections, with the columns of the dataset's ``data.subsections``."""
        return self._tables.subsections

    @cached_property
    def geometry(self):
        """Oriented 2D surface trace as a Shapely LineString.

        Mirrors ``FaultSubsectionData.geometry``: the coordinates as a single LineString. The
        child subsection traces are merged and oriented such that, when walking along the trace,
        the dip direction is to your right (right-hand rule). For vertical faults (dip ~ 90
        degrees), the original order is preserved.

        Per-subsection scalars (dip, depths, areas, etc.) are not aggregated here; read them from
        ``subsections`` and aggregate as needed.

        Returns:
            LineString of the merged, oriented surface trace (EPSG:4326).

        Raises:
            ValueError: If the subsections do not merge into a single contiguous trace.
        """
        return _parent_geometry(self.subsections)

    @cached_property
    def geometry_3d(self):
        """Merged dipping fault surface as a single Shapely PolygonZ.

        The 3D counterpart to ``geometry``: the child subsection surfaces are stitched along the
        merged, right-hand-rule oriented trace into a single closed PolygonZ. Each vertex is hung
        down-dip from ``upper_depth_km`` to ``lower_depth_km`` using its own subsection's ``dip``
        and ``dip_direction``. Coordinates are ``(lon, lat, depth_km)`` with depth positive-down.

        Child subsections are contiguous, so this is always a single hole-free PolygonZ.
        The surface is generally non-planar, so Shapely's 2D ``.area`` and ``.length`` are not
        meaningful on it.

        Returns:
            Shapely PolygonZ of the merged dipping surface (EPSG:4326).
        """
        return _parent_geometry_3d(self.subsections)


class ParentFaultMfd:
    """Dataset-backed view of the ruptures of a parent fault or a fault system arm.

    Args:
        dataset: The fault system dataset backing this view.
        parent_ids: Integer IDs of the parent faults: one for a single parent, several for an arm.
    """

    def __init__(self, dataset: FaultSystemDataset, *, parent_ids: list[int]) -> None:
        for parent_id in parent_ids:
            dataset._validate_parent_id(parent_id)
        self._dataset = dataset
        self._parent_ids = list(parent_ids)
        self._tables = _FaultSystemMfd(dataset, ids=self._parent_ids)

    def ruptures(
        self, *, deformation_model: DeformationModel | str | None = None
    ) -> gpd.GeoDataFrame:
        """Every rupture that includes any child subsection of these parents (EPSG:4326).

        Columns are as in the dataset's ``mfd.ruptures()``. ``contributions`` covers every parent
        the rupture touches (not just these). ``rate`` is the full rupture rate, with the
        GR/characteristic and mMax branch weights but not the deformation model weights (geologic
        2/3, geodetic 1/3). With no argument both deformation models are returned, so do not add
        rates across them. Each ``ruptures.csv`` stacks six MFD branches, so the same subsections
        can appear in several ruptures.

        Args:
            deformation_model: Keep one deformation model; None keeps both.

        Raises:
            ValueError: If the deformation model is unknown.
        """
        return self._tables.ruptures(deformation_model=deformation_model)

    def cumulative(self, *, deformation_model: DeformationModel | str) -> pd.DataFrame:
        """Cumulative MFD, N(M >= m), of the ruptures that include any child subsection.

        Each rupture is counted once, however many of the subsections it includes.

        Columns: ``deformation_model``, ``parent_id``, ``parent_name``, ``parent_name2``,
        ``magnitude`` (the USGS magnitudes, ascending), and ``cumulative_rate`` (annual). An arm of
        several parents has only ``parent_name`` to identify it.

        ``cumulative_rate`` includes the GR/characteristic and mMax branch weights, but not the
        deformation model weights (geologic 2/3, geodetic 1/3). The table is empty if there are
        no ruptures.

        Args:
            deformation_model: "geologic" or "geodetic". Required, because rates cannot be added
                across deformation models.

        Raises:
            ValueError: If the deformation model is unknown.
        """
        names = self._dataset._parent_names.set_index("parent_id").loc[self._parent_ids]
        labels = {"parent_name": names["parent_name"].iloc[0]}
        if len(self._parent_ids) == 1:
            labels = {
                "parent_id": int(self._parent_ids[0]),
                **labels,
                "parent_name2": names["parent_name2"].iloc[0],
            }
        return self._tables._rupture_set.cumulative(
            deformation_model=deformation_model, labels=labels
        )


class ParentFault:
    """Thin facade over a parent fault (or a fault system arm) and its child subsections.

    Give either an arm name (all parents of the arm, west to east) or a parent fault name (one
    parent), then use ``.data`` for subsection attributes and ``.mfd`` for the ruptures.

    Args:
        dataset: The fault system dataset backing this view.
        name: The arm name (e.g., "Denali West").
        name2: The parent fault name (e.g., "Denali (Boss Creek)").

    Raises:
        ValueError: If both or neither of ``name`` and ``name2`` are given, or if the name is not
            found in the dataset.

    Examples:
        >>> from parserf_ak import FaultModel, FaultSystemDataset, ParentFault
        >>> system = FaultSystemDataset(FaultModel.NSHMP_2023_AK)
        >>> pf = ParentFault(system, name="Denali West")
        >>> pf.data.parent_ids
        [4001, 4002, 4003, 4004, 4005]
        >>> pf2 = ParentFault(system, name2="Denali (Boss Creek)")
        >>> pf2.data.parent_ids
        [4001]
        >>> pf2.mfd.cumulative(deformation_model="geologic")
        ...
    """

    def __init__(
        self,
        dataset: FaultSystemDataset,
        *,
        name: str | None = None,
        name2: str | None = None,
    ) -> None:
        if (name is None) == (name2 is None):
            raise ValueError("Give exactly one of name and name2")
        self._dataset = dataset
        self._name = name
        self._name2 = name2
        if name is not None:
            self._parent_ids = dataset.get_parent_fault_ids(name=name)
        else:
            self._parent_ids = [dataset.get_parent_fault_id(name2=name2)]

    def __repr__(self) -> str:
        if self._name is not None:
            given = f"name='{self._name}'"
        else:
            given = f"name2='{self._name2}'"
        return (
            f"ParentFault(fault_model={self._dataset.model.name}, "
            f"{given}, parent_ids={self._parent_ids})"
        )

    @cached_property
    def data(self) -> ParentFaultData:
        """Parent fault attributes and child subsection data."""
        return ParentFaultData(self._dataset, parent_ids=self._parent_ids)

    @cached_property
    def mfd(self) -> ParentFaultMfd:
        """Ruptures of the child subsections."""
        return ParentFaultMfd(self._dataset, parent_ids=self._parent_ids)
