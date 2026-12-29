"""Private utility functions and internal classes for parserf_ak data processing."""

from __future__ import annotations

from functools import cached_property

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyproj import Geod
from shapely import LineString, MultiLineString, Point, Polygon
from shapely.ops import linemerge

from parserf_ak._crs import PROJECTED_CRS
from parserf_ak._tables import _with_rate_display

_GEOD = Geod(ellps="WGS84")

# Longest footprint edge (degrees) left unsplit before projecting
_SEGMENT_DEG = 0.05

# Trace ends closer than this (3D, meters) are one node when rupture lines are joined
_SAME_NODE_M = 2.0

# No degree of latitude is shorter than this (meters) on WGS84
_MIN_M_PER_DEG_LAT = 110_000.0


def _parse_indices(indices_str: str) -> set[int]:
    """Parse earthquake rupture forecast scenario rupture index strings.

    Converts strings like "2:0-1127:1126" into sets of integers like "{0, 1, 2, 1126, 1127}".

    Args:
        indices_str: String representation of one or multiple ranges.

    Returns:
        Set of all indices implied by indices_str.
    """
    chunks = indices_str.split("-")
    indices = set()
    for chunk in chunks:
        chunk = chunk.strip()
        if ":" in chunk:
            start_str, end_str = chunk.split(":")
            start, end = int(start_str), int(end_str)
            xmin, xmax = min(start, end), max(start, end)
            indices.update(range(xmin, xmax + 1))
        else:
            indices.add(int(chunk))
    return indices


def _share_end_nodes(traces: pd.Series, *, upper_depths_km: pd.Series) -> pd.Series:
    """Give trace ends that are within ``_SAME_NODE_M`` of each other identical coordinates.

    Used only for ruptures whose exact traces do not join into one line.

    Only the first and last vertex of each trace are compared and moved, in 3D with the upper
    depth as the end's depth. The two ends of one trace are never joined. A node takes the
    coordinates of the end with the lowest trace index.

    Args:
        traces: LineString per subsection, indexed by subsection index.
        upper_depths_km: Upper depth per subsection, with the index of ``traces``.

    Returns:
        A new Series; traces that need no change are the same geometry objects.
    """
    coords = [list(line.coords) for line in traces.sort_index()]
    index = traces.sort_index().index
    # Two ends per trace, ordered by subsection index: (trace number, vertex number)
    ends = [(n, vertex) for n in range(len(coords)) for vertex in (0, -1)]
    lon, lat = np.array([coords[n][vertex][:2] for n, vertex in ends]).T
    depth_m = np.repeat(upper_depths_km.loc[index].to_numpy(dtype=float) * 1000.0, 2)

    # Latitude alone is a safe prefilter: it holds at any latitude and across the antimeridian
    close_lat = np.abs(lat[:, None] - lat[None, :]) <= _SAME_NODE_M / _MIN_M_PER_DEG_LAT
    first, second = np.nonzero(np.triu(close_lat, k=1))
    _, _, horizontal_m = _GEOD.inv(lon[first], lat[first], lon[second], lat[second])
    same = np.hypot(horizontal_m, depth_m[first] - depth_m[second]) <= _SAME_NODE_M

    node_of = list(range(len(ends)))
    members = {i: [i] for i in node_of}
    for i, j in zip(first[same], second[same]):
        keep, drop = sorted((node_of[i], node_of[j]))
        traces_kept = {ends[k][0] for k in members[keep]}
        if keep == drop or any(ends[k][0] in traces_kept for k in members[drop]):
            continue
        for k in members[drop]:
            node_of[k] = keep
        members[keep] += members.pop(drop)

    changed = set()
    for end, node in enumerate(node_of):
        (n, vertex), (node_n, node_vertex) = ends[end], ends[node]
        if coords[n][vertex] != coords[node_n][node_vertex]:
            coords[n][vertex] = coords[node_n][node_vertex]
            changed.add(n)

    shared = traces.copy()
    for n in changed:
        shared.loc[index[n]] = LineString(coords[n])
    return shared


def _merge_geometry(parsed_indices, index_to_geom):
    """Merge fault subsection geometries into a single line geometry.

    Only exactly equal ends are joined. A rupture that stays in several lines is joined again by
    the caller, from traces with the 2 m shared nodes (see ``_share_end_nodes``).

    Args:
        parsed_indices: Set of subsection indices for a rupture.
        index_to_geom: Dict mapping subsection index to its LineString geometry.

    Returns:
        A LineString (if sections connect) or MultiLineString (if they don't), or None if no
        geometries found.
    """
    geoms = [index_to_geom[i] for i in sorted(parsed_indices) if i in index_to_geom]
    if len(geoms) == 0:
        return None
    if len(geoms) == 1:
        return geoms[0]
    return linemerge(MultiLineString(geoms))


def _surface_from_trace(
    coords, upper_depths, lower_depths, dips, dip_directions
) -> Polygon | None:
    """Build a dipping fault surface as a PolygonZ from a surface trace.

    Each trace vertex is placed at its upper seismogenic depth to form the top edge, then offset
    down-dip (geodesically, along the dip-direction azimuth) and dropped to the lower depth to form
    the bottom edge. The top edge and reversed bottom edge are stitched into a single closed ring.

    The down-dip horizontal offset is ``H = (lower - upper) / tan(dip)``; vertical faults
    (dip within 1 degree of 90) use ``H = 0``. The surface is generally non-planar.

    Args:
        coords: Sequence of (lon, lat) surface-trace vertices.
        upper_depths: Per-vertex upper seismogenic depth in km.
        lower_depths: Per-vertex lower seismogenic depth in km.
        dips: Per-vertex dip angle in degrees.
        dip_directions: Per-vertex dip direction in degrees from north.

    Returns:
        A Shapely PolygonZ with (lon, lat, depth_km) coordinates (depth positive-down), or None if
        fewer than two vertices are supplied.
    """
    coords = list(coords)
    if len(coords) < 2:
        return None
    top = []
    bottom = []
    for (lon, lat), upper, lower, dip, dip_direction in zip(
        coords, upper_depths, lower_depths, dips, dip_directions
    ):
        if np.isclose(dip, 90.0, atol=1.0):
            offset_m = 0.0
        else:
            offset_m = (lower - upper) / np.tan(np.radians(dip)) * 1000.0
        lon_b, lat_b, _ = _GEOD.fwd(lon, lat, dip_direction, offset_m)
        top.append((lon, lat, upper))
        bottom.append((lon_b, lat_b, lower))
    return Polygon(top + bottom[::-1])


def _subsection_geometry_3d(row) -> Polygon | None:
    """Build a single subsection's dipping surface PolygonZ.

    Args:
        row: A subsection row with ``geometry`` (LineString), ``upper_depth_km``,
            ``lower_depth_km``, ``dip``, and ``dip_direction``.

    Returns:
        A Shapely PolygonZ in (lon, lat, depth_km), or None for a degenerate trace.
    """
    coords = [(x, y) for x, y, *_ in row["geometry"].coords]
    n = len(coords)
    return _surface_from_trace(
        coords,
        [row["upper_depth_km"]] * n,
        [row["lower_depth_km"]] * n,
        [row["dip"]] * n,
        [row["dip_direction"]] * n,
    )


def _filter_branches(
    table: pd.DataFrame, *, reference: pd.DataFrame, **branches: str | None
) -> pd.DataFrame:
    """Filter a table by optional branch arguments.

    Args:
        table: Table to filter.
        reference: Whole-dataset table that defines the valid values, so that a valid value with no
            rows in ``table`` gives an empty result rather than an error.
        **branches: Column name and the value to keep; None keeps all.

    Returns:
        A new table with a 0..n-1 index, safe for the caller to modify.

    Raises:
        ValueError: If a value is not found in that column of ``reference``.
    """
    mask = np.ones(len(table), dtype=bool)
    for column, value in branches.items():
        if value is None:
            continue
        valid = reference[column].unique().tolist()
        if value not in valid:
            raise ValueError(f"Unknown {column} {value!r}; valid values are {valid}")
        mask &= (table[column] == str(value)).to_numpy()
    return table.loc[mask].reset_index(drop=True)


def _footprint_distances_km(footprints: gpd.GeoSeries, *, lat: float, lon: float) -> pd.Series:
    """Distance from a site to each map-view footprint.

    The closest point is picked in ``PROJECTED_CRS`` (picking it in degrees is badly wrong for long
    sources) and the distance to it is measured on the WGS84 ellipsoid.

    Args:
        footprints: Map-view footprint Polygons without holes, in EPSG:4326. Zero-width polygons
            of vertical faults are accepted as they are.
        lat: Site latitude in decimal degrees.
        lon: Site longitude in decimal degrees.

    Returns:
        Series with the index of ``footprints``, in km. Zero for a site inside a footprint.
    """
    # Segmentize the rings, not the polygons: GEOS rebuilds a polygon it densifies, which destroys
    # the zero-width footprints of vertical faults
    rings = shapely.get_exterior_ring(footprints.force_2d().to_numpy())
    polygons = shapely.polygons(shapely.segmentize(rings, _SEGMENT_DEG))
    projected = gpd.GeoSeries(polygons, crs="EPSG:4326").to_crs(PROJECTED_CRS)
    site = gpd.GeoSeries([Point(lon, lat)], crs="EPSG:4326").to_crs(PROJECTED_CRS).iloc[0]
    lines = shapely.shortest_line(site, projected.to_numpy())
    nearest = gpd.GeoSeries(shapely.get_point(lines, 1), crs=PROJECTED_CRS).to_crs("EPSG:4326")
    _, _, dist_m = _GEOD.inv(
        np.full(len(nearest), lon),
        np.full(len(nearest), lat),
        nearest.x.to_numpy(),
        nearest.y.to_numpy(),
    )
    # A zero-length line means the site is inside: avoid projection round-off
    dist_km = np.where(shapely.length(lines) == 0, 0.0, dist_m / 1000.0)
    return pd.Series(dist_km, index=footprints.index)


def _join_lines(lines: list[LineString]) -> list[tuple[float, ...]]:
    """Coordinates of lines that follow each other end to start, shared vertices listed once."""
    coords = list(lines[0].coords)
    for line in lines[1:]:
        if line.coords[0] != coords[-1]:
            raise ValueError(f"Section traces do not join: {coords[-1]} and {line.coords[0]}")
        coords.extend(line.coords[1:])
    return coords


def _join_sections(traces: list[MultiLineString]) -> tuple[LineString, Polygon]:
    """Join adjacent subduction sections into one upper edge and one surface.

    Args:
        traces: One MultiLineString (upper trace, lower trace; z is depth in km) per section, in
            along-strike order.

    Returns:
        The upper edge (LineString Z) and the surface (Polygon Z) made of the upper edge and the
        reversed lower edge.

    Raises:
        ValueError: If neighboring traces do not share endpoints, or the surface is invalid in map
            view (e.g. twisted because the upper and lower traces run in opposite directions).
    """
    uppers, lowers = zip(*(trace.geoms for trace in traces))
    upper = _join_lines(uppers)
    surface = Polygon(upper + _join_lines(lowers)[::-1])
    if not surface.is_valid:
        raise ValueError(f"Invalid section surface: {shapely.is_valid_reason(surface)}")
    return LineString(upper), surface


def _dip_direction(trace: LineString) -> float:
    """Dip direction (degrees) of a trace: azimuth from its first to last vertex, plus 90."""
    lon1, lat1 = trace.coords[0][:2]
    lon2, lat2 = trace.coords[-1][:2]
    azimuth, _, _ = _GEOD.inv(lon1, lat1, lon2, lat2)
    return (azimuth + 90.0) % 360.0


def _parent_area_pcts(
    parsed_indices: set[int],
    index_to_area: dict[int, float],
    index_to_parent_id: dict[int, int],
) -> list[tuple[int, float]]:
    """Compute area percentage contribution by parent fault ID for a rupture.

    Args:
        parsed_indices: Set of subsection indices participating in the rupture.
        index_to_area: Dict mapping subsection index to area in km².
        index_to_parent_id: Dict mapping subsection index to parent fault ID.

    Returns:
        List of (parent_id, area_pct) tuples, one per contributing parent fault.
    """
    parent_areas: dict[int, float] = {}
    for i in parsed_indices:
        if i in index_to_area and i in index_to_parent_id:
            pid = index_to_parent_id[i]
            parent_areas[pid] = parent_areas.get(pid, 0.0) + index_to_area[i]
    total = sum(parent_areas.values())
    if total == 0:
        return []
    return [(int(pid), area / total * 100.0) for pid, area in parent_areas.items()]


def _orient_trace(line: LineString, dip: float, dip_direction: float) -> LineString:
    """Orient a fault trace so that dip direction is to the right (right-hand rule).

    For vertical faults (dip within 1 degree of 90), the original order is preserved.

    Args:
        line: LineString of the merged surface trace.
        dip: Fault dip angle in degrees.
        dip_direction: Dip direction in degrees from north.

    Returns:
        LineString in right-hand-rule order (possibly reversed).
    """
    if np.isclose(dip, 90.0, atol=1.0):
        return line

    coords = line.coords
    lon1, lat1 = coords[0][0], coords[0][1]
    lon2, lat2 = coords[-1][0], coords[-1][1]
    az_trace, _, _ = _GEOD.inv(lon1, lat1, lon2, lat2)

    az_expected = (dip_direction - 90) % 360
    diff = ((az_trace - az_expected + 180) % 360) - 180
    if abs(diff) > 90:
        return line.reverse()
    return line


def _parent_surface_trace(
    geometries: list[LineString],
    dip: float,
    dip_direction: float,
) -> LineString:
    """Merge subsection geometries into an oriented parent fault surface trace.

    Args:
        geometries: List of subsection LineString geometries.
        dip: Representative dip angle in degrees.
        dip_direction: Representative dip direction in degrees from north.

    Returns:
        LineString of the merged, oriented surface trace (right-hand rule).

    Raises:
        ValueError: If the subsections do not merge into a single contiguous trace.
    """
    merged = linemerge(MultiLineString(geometries))
    if not isinstance(merged, LineString):
        raise ValueError("Parent subsections do not merge into a single contiguous trace.")
    return _orient_trace(merged, dip, dip_direction)


def _parent_geometry(subsections: pd.DataFrame) -> LineString:
    """Build a parent fault's merged, oriented surface trace from its subsections.

    The merged trace is oriented by the right-hand rule (dip direction to the right). An
    area-weighted dip and dip direction are computed internally solely to drive that
    orientation; they are an implementation detail and are not exposed as parent-level
    aggregates.

    Args:
        subsections: DataFrame of child subsections with ``geometry``, ``dip``,
            ``dip_direction``, and ``area_km2`` columns.

    Returns:
        LineString of the merged, oriented surface trace (right-hand rule).
    """
    weights = subsections["area_km2"]
    dip = (subsections["dip"] * weights).sum() / weights.sum()
    dip_direction = (subsections["dip_direction"] * weights).sum() / weights.sum()
    return _parent_surface_trace(subsections["geometry"].tolist(), dip, dip_direction)


def _parent_geometry_3d(subsections: pd.DataFrame) -> Polygon:
    """Build a parent fault's dipping surface as a single PolygonZ.

    Reuses the merged, right-hand-rule oriented surface trace from :func:`_parent_geometry` to get
    the globally ordered top-edge vertices, then offsets each vertex down-dip using that vertex's
    own subsection ``dip``, ``dip_direction``, and depths (looked up by coordinate). Child
    subsections of a parent are contiguous, so the result is a single hole-free PolygonZ.

    Args:
        subsections: DataFrame of child subsections with ``geometry``, ``dip``, ``dip_direction``,
            ``upper_depth_km``, ``lower_depth_km``, and ``area_km2`` columns.

    Returns:
        A Shapely PolygonZ in (lon, lat, depth_km).

    Raises:
        ValueError: If the subsections do not merge into a single contiguous trace.
    """
    trace = _parent_geometry(subsections)
    lookup: dict[tuple[float, float], tuple[float, float, float, float]] = {}
    for _, sub in subsections.iterrows():
        params = (
            sub["upper_depth_km"],
            sub["lower_depth_km"],
            sub["dip"],
            sub["dip_direction"],
        )
        for x, y, *_ in sub["geometry"].coords:
            lookup[(round(x, 6), round(y, 6))] = params

    coords = [(x, y) for x, y, *_ in trace.coords]
    params_per_vertex = [lookup[(round(lon, 6), round(lat, 6))] for lon, lat in coords]
    uppers, lowers, dips, dip_directions = zip(*params_per_vertex)
    return _surface_from_trace(coords, uppers, lowers, dips, dip_directions)


class _RuptureSet:
    """Ruptures of the fault system that involve any of some subsections.

    Geometry, dimensions, and contributions are computed once per rupture, for the selected
    ruptures only, and are shared by both deformation models.

    Args:
        dataset: The fault system dataset backing this query.
        indices: Subsection indices to filter by; None gives all ruptures.
    """

    def __init__(self, dataset, *, indices: frozenset[int] | None = None) -> None:
        self._dataset = dataset
        self._indices = indices

    def ruptures(self, *, deformation_model: str | None = None) -> gpd.GeoDataFrame:
        """A new table of the ruptures, as described in the dataset's ``mfd.ruptures()``."""
        table = _filter_branches(
            self._table,
            reference=pd.DataFrame({"deformation_model": list(self._dataset._rates)}),
            deformation_model=deformation_model,
        )
        # Lists are mutable: don't hand out the cached ones
        table["contributions"] = table["contributions"].map(list)
        return _with_rate_display(table)

    def cumulative(
        self, *, deformation_model: str, labels: dict[str, int | str] | None = None
    ) -> pd.DataFrame:
        """A new table of N(M >= m), with each rupture of the set counted once.

        Args:
            deformation_model: The deformation model to use.
            labels: Columns that identify the source, repeated on every row.

        Returns:
            Table with ``deformation_model``, the label columns, ``magnitude`` (unique values,
            ascending), and ``cumulative_rate``. Empty if the set has no ruptures.

        Raises:
            ValueError: If the deformation model is unknown or None.
        """
        valid = list(self._dataset._rates)
        if deformation_model not in valid:
            raise ValueError(
                f"Unknown deformation_model {deformation_model!r}; valid values are {valid}"
            )
        filtered = self._filtered
        rates = self._dataset._rates[deformation_model].loc[filtered.index]
        binned = rates.groupby(filtered["m"]).sum()
        table = pd.DataFrame(
            {
                "magnitude": binned.index.to_numpy(),
                "cumulative_rate": np.cumsum(binned.to_numpy()[::-1])[::-1],
            }
        )
        columns = {"deformation_model": str(deformation_model), **(labels or {})}
        for position, (column, value) in enumerate(columns.items()):
            # The dtype is given so that an empty table has the same dtypes
            table.insert(position, column, pd.Series(value, index=table.index, dtype=type(value)))
        return _with_rate_display(table)

    @cached_property
    def _filtered(self) -> pd.DataFrame:
        """Rows of the shared rupture table involving any of the target subsections."""
        all_rups = self._dataset._ruptures
        if self._indices is None:
            return all_rups
        mask = [not s.isdisjoint(self._indices) for s in all_rups["parsed_indices"]]
        return all_rups.loc[np.array(mask, dtype=bool)]

    @cached_property
    def _enriched(self) -> gpd.GeoDataFrame:
        """One row per rupture with everything but the deformation model and rate."""
        subsections = self._dataset._subsections
        geometry_map = subsections["geometry"].to_dict()
        length_map = subsections["length_km"].to_dict()
        area_map = subsections["area_km2"].to_dict()
        parent_id_map = subsections["parent_id"].to_dict()

        filtered = self._filtered
        index_sets = filtered["parsed_indices"]
        df = filtered.drop(columns="parsed_indices")
        df.insert(0, "rupture_id", filtered.index)
        df["length_km"] = np.array(
            [sum(length_map[i] for i in s) for s in index_sets], dtype=float
        )
        df["area_km2"] = np.array([sum(area_map[i] for i in s) for s in index_sets], dtype=float)
        df["contributions"] = pd.Series(
            [_parent_area_pcts(s, area_map, parent_id_map) for s in index_sets],
            index=df.index,
            dtype=object,
        )
        geometry = [_merge_geometry(s, geometry_map) for s in index_sets]
        split = [k for k, line in enumerate(geometry) if isinstance(line, MultiLineString)]
        if split:
            shared_map = self._dataset._rupture_traces.to_dict()
            for k in split:
                geometry[k] = _merge_geometry(index_sets.iloc[k], shared_map)
        return gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")

    @cached_property
    def _table(self) -> gpd.GeoDataFrame:
        """The enriched ruptures, one row per deformation model, sorted by rupture id."""
        base = self._enriched
        frames = []
        for deformation_model, rates in self._dataset._rates.items():
            frame = base.copy()
            frame["deformation_model"] = pd.Series(deformation_model, index=base.index, dtype=str)
            frame["rate"] = rates.loc[base.index]
            frames.append(frame)
        columns = [
            "deformation_model",
            "rupture_id",
            "m",
            "rate",
            "depth",
            "dip",
            "width",
            "rake",
            "length_km",
            "area_km2",
            "contributions",
            "geometry",
        ]
        table = pd.concat(frames, ignore_index=True)[columns]
        # Stable: geologic stays before geodetic
        return table.sort_values("rupture_id", kind="stable", ignore_index=True)
