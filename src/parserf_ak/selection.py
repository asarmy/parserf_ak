"""Spatial selection of gridded seismicity nodes."""

from __future__ import annotations

from functools import cached_property

import numpy as np
import pandas as pd
import pyproj


class GridSelection:
    """Scoped view of a gridded seismicity PDF within a radius of a site.

    Filters a PDF table to nodes within a WGS84 geodesic distance of the given coordinate.

    Args:
        df: PDF table with ``lon`` and ``lat`` columns, e.g. from ``GridView.pdf()``.
        lat: Site latitude in decimal degrees.
        lon: Site longitude in decimal degrees.
        dist_km: Search radius in kilometers.

    Examples:
        >>> from parserf_ak import Declustering, FaultModel, GridModelDataset, Smoothing
        >>> from parserf_ak import GridSelection
        >>> ds = GridModelDataset(FaultModel.NSHMP_2023_AK)
        >>> pdf = ds.crustal.pdf(Declustering.R85, Smoothing.ADAPTIVE)
        >>> gs = GridSelection(pdf, lat=64.84, lon=-147.72, dist_km=200)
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
