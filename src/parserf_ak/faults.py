"""Single crustal fault view objects of a rupture forecast."""

from __future__ import annotations

from functools import cached_property

import pandas as pd
from shapely import LineString, Polygon

from parserf_ak.models import CrustalFaultDataset, DeformationModel, _CrustalFaultsMfd


class CrustalFaultData:
    """Dataset-backed view of a single crustal fault's attributes.

    Args:
        faults: The crustal fault dataset backing this view.
        name: The fault name (e.g., "Castle Mountain").

    Raises:
        ValueError: If the name is not found in the dataset.
    """

    def __init__(self, faults: CrustalFaultDataset, *, name: str) -> None:
        fault_id = faults.get_fault_ids(name=name)[0]
        self._row = faults._faults.set_index("id", drop=False).loc[fault_id]

    @property
    def id(self) -> int:
        """USGS source id."""
        return int(self._row["id"])

    @property
    def name(self) -> str:
        """Fault name."""
        return self._row["name"]  # type: ignore

    @property
    def dip(self) -> float:
        """Dip angle in degrees."""
        return float(self._row["dip"])

    @property
    def rake(self) -> float:
        """Rake angle in degrees."""
        return float(self._row["rake"])

    @property
    def upper_depth_km(self) -> float:
        """Upper seismogenic depth in km."""
        return float(self._row["upper_depth_km"])

    @property
    def lower_depth_km(self) -> float:
        """Lower seismogenic depth in km."""
        return float(self._row["lower_depth_km"])

    @property
    def length_km(self) -> float:
        """Fault length in km (USGS value)."""
        return float(self._row["length_km"])

    @property
    def slip_rate(self) -> dict[str, float]:
        """Slip rate in mm/yr for each deformation model."""
        return {
            model.value: float(self._row[f"slip_rate_mm_yr_{model}"]) for model in DeformationModel
        }

    @property
    def geometry(self) -> LineString:
        """Shapely LineString of the surface trace (EPSG:4326)."""
        return self._row["geometry"]

    @property
    def geometry_3d(self) -> Polygon:
        """Shapely PolygonZ of the dipping fault surface (EPSG:4326).

        The surface trace is hung down-dip to the lower seismogenic depth. Coordinates are
        ``(lon, lat, depth_km)`` with depth positive-down. Shapely's 2D ``.area`` and ``.length``
        are not meaningful on it; use ``area_km2`` and ``length_km``.
        """
        return self._row["geometry_3d"]

    @property
    def dip_direction(self) -> float:
        """Dip direction in degrees. Computed, not a USGS value.

        Follows the rule of the USGS hazard engine: the azimuth from the first to the last trace
        vertex, plus 90 degrees.
        """
        return float(self._row["dip_direction"])

    @property
    def width_km(self) -> float:
        """Down-dip width in km: depth range / sin(dip). Computed, not a USGS value."""
        return float(self._row["width_km"])

    @property
    def area_km2(self) -> float:
        """Area in km²: length times width. Computed, not a USGS value."""
        return float(self._row["area_km2"])


class CrustalFaultMfd:
    """Dataset-backed view of a single crustal fault's magnitude frequency distributions.

    Args:
        faults: The crustal fault dataset backing this view.
        name: The fault name (e.g., "Castle Mountain").

    Raises:
        ValueError: If the name is not found in the dataset.
    """

    def __init__(self, faults: CrustalFaultDataset, *, name: str) -> None:
        self._tables = _CrustalFaultsMfd(faults, ids=faults.get_fault_ids(name=name))

    def characteristic(
        self, *, deformation_model: DeformationModel | str | None = None
    ) -> pd.DataFrame:
        """Characteristic magnitude branches.

        Columns: ``deformation_model``, ``slip_rate`` (mm/yr), ``mag_id``, ``m``, ``sig_m``,
        ``n_sig``, ``wt_mfd``, ``wt_mag``.

        Args:
            deformation_model: Keep one deformation model; None keeps both.

        Raises:
            ValueError: If the deformation model is unknown.
        """
        table = self._tables.characteristic(deformation_model=deformation_model)
        return table.drop(columns=["id", "name"])

    def gr(self, *, deformation_model: DeformationModel | str | None = None) -> pd.DataFrame:
        """Gutenberg-Richter branches.

        Columns: ``deformation_model``, ``slip_rate`` (mm/yr), ``mag_id``, ``mmin``, ``mmax``,
        ``b``, ``dm``, ``wt_mfd``, ``wt_mag``. Empty for a fault with no GR branch (M <= 6.5).

        Args:
            deformation_model: Keep one deformation model; None keeps both.

        Raises:
            ValueError: If the deformation model is unknown.
        """
        table = self._tables.gr(deformation_model=deformation_model)
        return table.drop(columns=["id", "name"])


class CrustalFault:
    """Thin facade over a single crustal fault.

    Exposes ``.data`` for attributes and geometry and ``.mfd`` for the MFD tables.

    Args:
        faults: The crustal fault dataset backing this view.
        name: The fault name (e.g., "Castle Mountain").

    Raises:
        ValueError: If the name is not found in the dataset.

    Examples:
        >>> from parserf_ak import CrustalFault, CrustalFaultDataset, FaultModel
        >>> faults = CrustalFaultDataset(FaultModel.NSHMP_2023_AK)
        >>> cm = CrustalFault(faults, name="Castle Mountain")
        >>> cm.data.dip
        85.0
        >>> cm.mfd.gr(deformation_model="geologic")
        ...
    """

    def __init__(self, faults: CrustalFaultDataset, *, name: str) -> None:
        faults.get_fault_ids(name=name)
        self._faults = faults
        self._name = name

    def __repr__(self) -> str:
        return f"CrustalFault(fault_model={self._faults.model.name}, name='{self._name}')"

    @cached_property
    def data(self) -> CrustalFaultData:
        """Attributes and geometry."""
        return CrustalFaultData(self._faults, name=self._name)

    @cached_property
    def mfd(self) -> CrustalFaultMfd:
        """MFD tables."""
        return CrustalFaultMfd(self._faults, name=self._name)
