"""Single crustal zone view objects of a rupture forecast."""

from __future__ import annotations

import pandas as pd
from shapely import Polygon

from parserf_ak.models import ZoneDataset


class Zone:
    """A single crustal zone.

    The tables have no weights: the 1/3 weight of Coast Shear Zone, Pamplona, and Northern Alaska
    Range is not applied. See :class:`~parserf_ak.models.ZoneDataset`.

    Args:
        zones: The zone dataset backing this view.
        name: The zone name (e.g., "Cook Inlet").

    Raises:
        ValueError: If the name is not found in the dataset.

    Examples:
        >>> from parserf_ak import FaultModel, Zone, ZoneDataset
        >>> zones = ZoneDataset(FaultModel.NSHMP_2023_AK)
        >>> cook = Zone(zones, name="Cook Inlet")
        >>> cook.strike
        30.0
        >>> cook.nodes
        ...
    """

    def __init__(self, zones: ZoneDataset, *, name: str) -> None:
        self._id = zones.get_zone_ids(name=name)[0]
        self._zones = zones
        self._row = zones._polygon_rows(ids=[self._id]).iloc[0]

    def __repr__(self) -> str:
        return f"Zone(fault_model={self._zones.model.name}, name='{self.name}')"

    @property
    def id(self) -> int:
        """USGS source id."""
        return self._id

    @property
    def name(self) -> str:
        """Zone name."""
        return self._row["name"]  # type: ignore

    @property
    def geometry(self) -> Polygon:
        """Shapely Polygon of the zone (EPSG:4326)."""
        return self._row["geometry"]

    @property
    def strike(self) -> float:
        """Rupture strike in degrees."""
        return float(self._row["strike"])

    @property
    def style(self) -> str:
        """Focal mechanism style: "REVERSE" or "STRIKE_SLIP"."""
        return self._row["style"]  # type: ignore

    @property
    def mfd(self) -> pd.DataFrame:
        """MFD parameters (GR), one row. Columns: ``b``, ``mmin``, ``mmax``, ``dm``."""
        table = self._zones._table_rows(self._zones._mfd, ids=[self._id])
        return table.drop(columns=["id", "name"])

    @property
    def nodes(self) -> pd.DataFrame:
        """All grid nodes of the zone. Columns: ``lon``, ``lat``, ``a``.

        ``a`` is log10, incremental per 0.1 magnitude bin: the annual rate of a node in the bin
        centered on M is ``10**(a - b * M)``. The 1/3 zone weight is not applied.
        """
        table = self._zones._table_rows(self._zones._nodes, ids=[self._id])
        return table.drop(columns=["id", "name"])
