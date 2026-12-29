"""Private table classes that print rate columns in scientific notation.

Display only: values, dtypes, ``to_csv``, and calculations are those of a plain (Geo)DataFrame.
"""

from __future__ import annotations

import geopandas as gpd
import pandas as pd

_RATE_COLUMNS = ("rate", "cumulative_rate")


class _RateDisplay:
    """Supply a formatter for the rate columns to the text and HTML renderings of a table."""

    _plain_class: type[pd.DataFrame]

    def to_string(self, buf=None, **kwargs) -> str | None:
        # pandas prints the class name of an empty table, which has no rates to format
        if self.empty:
            return self._plain_class(self).to_string(buf, **kwargs)
        return super().to_string(buf, **self._add_rate_formatter(kwargs))

    def to_html(self, buf=None, **kwargs) -> str | None:
        return super().to_html(buf, **self._add_rate_formatter(kwargs))

    def _repr_html_(self) -> str | None:
        # pandas builds the notebook table without going through to_html
        if self._info_repr() or not pd.get_option("display.notebook_repr_html"):
            return super()._repr_html_()
        max_rows = pd.get_option("display.max_rows")
        min_rows = pd.get_option("display.min_rows")
        # to_html has no min_rows: apply it as pandas does to a table that is truncated
        if max_rows and min_rows and len(self) > max_rows:
            max_rows = min(min_rows, max_rows)
        return self.to_html(
            max_rows=max_rows,
            max_cols=pd.get_option("display.max_columns"),
            show_dimensions=pd.get_option("display.show_dimensions"),
            notebook=True,
        )

    def _add_rate_formatter(self, kwargs: dict) -> dict:
        """Add the rate column formatter unless the caller's own formatting covers it."""
        formatters = kwargs.get("formatters")
        if kwargs.get("float_format") is not None:
            return kwargs
        if formatters is not None and not isinstance(formatters, dict):
            return kwargs
        numeric = []
        for column in _RATE_COLUMNS:
            dtypes = self.dtypes[self.columns == column]
            if not dtypes.empty and all(
                pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype)
                for dtype in dtypes
            ):
                numeric.append(column)
        if not numeric:
            return kwargs
        na_rep = kwargs.get("na_rep", "NaN")

        def format_rate(value: float) -> str:
            return na_rep if pd.isna(value) else f"{value:.5e}"

        return {
            **kwargs,
            "formatters": {**dict.fromkeys(numeric, format_rate), **(formatters or {})},
        }


class _RateFrame(_RateDisplay, pd.DataFrame):
    """DataFrame that prints rate columns in scientific notation."""

    _plain_class = pd.DataFrame

    @property
    def _constructor(self) -> type[_RateFrame]:
        return _RateFrame


class _RateGeoFrame(_RateDisplay, gpd.GeoDataFrame):
    """GeoDataFrame that prints rate columns in scientific notation.

    geopandas turns results without geometry into a plain DataFrame in the methods overridden
    here; each one switches that to ``_RateFrame``.
    """

    _plain_class = gpd.GeoDataFrame

    @classmethod
    def _geodataframe_constructor_with_fallback(cls, *args, **kwargs) -> pd.DataFrame:
        return _with_rate_display(super()._geodataframe_constructor_with_fallback(*args, **kwargs))

    def __getitem__(self, key):
        result = super().__getitem__(key)
        if type(result) is pd.DataFrame:
            _with_rate_display(result)
        return result

    def __delitem__(self, key) -> None:
        super().__delitem__(key)
        # Deleting the last geometry column downcasts the table in place
        if type(self) is pd.DataFrame:
            _with_rate_display(self)


def _with_rate_display(table: pd.DataFrame) -> pd.DataFrame:
    """Switch a plain (Geo)DataFrame, in place, to the class that formats rate columns."""
    if type(table) is gpd.GeoDataFrame:
        table.__class__ = _RateGeoFrame
    elif type(table) is pd.DataFrame:
        table.__class__ = _RateFrame
    return table
