"""Data access layer for the NSHM Alaska 2023 gridded seismicity model."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from functools import cache, cached_property
from pathlib import Path

import pandas as pd


class FaultModel(IntEnum):
    """Model identifiers with shorthand integer values.

    Attributes:
        NSHMP_2023_AK: USGS NSHM Alaska 2023, v3.0.1.
    """

    NSHMP_2023_AK = 2023


_VERSION_MAP = {
    FaultModel.NSHMP_2023_AK: "nshm-alaska-v3.0.1",
}


class Declustering(StrEnum):
    """Declustering method used to build a spatial PDF.

    Attributes:
        GK: Gardner and Knopoff (1974).
        NN: Nearest neighbor (Zaliapin and Ben-Zion, 2020).
        R85: Reasenberg (1985).
    """

    GK = "gk"
    NN = "nn"
    R85 = "r85"


class Smoothing(StrEnum):
    """Smoothing kernel used to build a spatial PDF.

    Attributes:
        ADAPTIVE: Adaptive kernel.
        FIXED: Fixed kernel.
    """

    ADAPTIVE = "adaptive"
    FIXED = "fixed"


@dataclass(frozen=True)
class MfdBranch:
    """One raw branch of a magnitude frequency distribution logic tree.

    Args:
        id: Branch id from the file, e.g. ``"M1:R2"``.
        weight: Branch weight from the file.
        type: MFD type: ``"GR"``, ``"GR_MMAX_GR"`` or ``"GR_TAPER"``.
        params: All other MFD parameters as given in the file (``a``, ``b``, ``mMin``, ``mMax``
            and, for ``GR_TAPER``, ``mc``). The file key ``Δm`` is renamed ``dm``.
    """

    id: str
    weight: float
    type: str
    params: dict[str, float]


@dataclass(frozen=True)
class _GridSpec:
    """What varies between the four grids: where the files are and how they are named.

    Args:
        folder: ``grid-data`` folder, relative to the model root.
        prefix: Token after ``pdf-ak-`` in the file names.
        mfd_map: MFD map file, relative to the model root.
        mfd_key: Key of this grid's MFD tree in the MFD map.
        uniform: True if there is one PDF file with no declustering or smoothing branches.
    """

    folder: str
    prefix: str
    mfd_map: str
    mfd_key: str
    uniform: bool = False


# Per-grid file locations: the only place folder and file naming appear.
_GRID_SPECS = {
    "crustal": _GridSpec(
        folder="active-crust/grid/grid-data",
        prefix="crustal",
        mfd_map="active-crust/grid/mfd-map.json",
        mfd_key="crustal-full",
    ),
    "slab": _GridSpec(
        folder="subduction/grid/grid-data",
        prefix="slab",
        mfd_map="subduction/grid/mfd-map.json",
        mfd_key="slab-full",
    ),
    "interface_lo_mag": _GridSpec(
        folder="subduction/grid/grid-data",
        prefix="interface",
        mfd_map="subduction/grid/mfd-map.json",
        mfd_key="interface-full-lo-mag",
    ),
    "interface_hi_mag": _GridSpec(
        folder="subduction/grid/grid-data",
        prefix="interface",
        mfd_map="subduction/grid/mfd-map.json",
        mfd_key="interface-full-hi-mag",
        uniform=True,
    ),
}


@cache
def _read_pdf(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _read_mfd_branches(path: Path, key: str) -> list[MfdBranch]:
    with open(path, encoding="utf-8") as f:
        tree = json.load(f)
    if key not in tree:
        raise KeyError(f"MFD tree {key!r} not found in {path}")

    branches = []
    for record in tree[key]:
        value = dict(record["value"])
        mfd_type = value.pop("type")
        params = {("dm" if name == "Δm" else name): number for name, number in value.items()}
        branches.append(
            MfdBranch(id=record["id"], weight=record["weight"], type=mfd_type, params=params)
        )
    return branches


@dataclass(frozen=True)
class GridView:
    """Spatial PDFs and MFD branches for one gridded seismicity source.

    Not created directly: use the attributes of :class:`GridModelDataset`.

    Attributes:
        mfd_branches: Raw, unaveraged MFD logic tree branches in file order.
    """

    _model_root: Path
    _spec: _GridSpec

    def pdf(
        self,
        declustering: Declustering | None = None,
        smoothing: Smoothing | None = None,
    ) -> pd.DataFrame:
        """Raw spatial PDF table for one declustering and smoothing branch.

        Each branch is read from disk on first use and cached. The returned DataFrame is the
        cached object, so copy it before modifying it.

        Crustal tables have columns ``lon``, ``lat``, ``mMax``, ``pdf``; ``mMax`` is NaN at most
        nodes. Slab and interface tables have columns ``lon``, ``lat``, ``depth``, ``pdf``.

        The interface hi-mag (M7-8) grid has a single uniform PDF, so for it ``pdf()`` takes
        no arguments. All other grids require both.

        Args:
            declustering: Declustering method.
            smoothing: Smoothing kernel.

        Raises:
            ValueError: If an argument is missing, or is given for the uniform grid.
        """
        spec = self._spec
        if spec.uniform:
            if declustering is not None or smoothing is not None:
                raise ValueError("This grid has one uniform PDF: call pdf() with no arguments")
            name = f"pdf-ak-{spec.prefix}-uniform.csv"
        else:
            if declustering is None or smoothing is None:
                raise ValueError("Both declustering and smoothing are required for this grid")
            name = f"pdf-ak-{spec.prefix}-{Declustering(declustering)}-{Smoothing(smoothing)}.csv"
        return _read_pdf(self._model_root / spec.folder / name)

    @cached_property
    def mfd_branches(self) -> list[MfdBranch]:
        return _read_mfd_branches(self._model_root / self._spec.mfd_map, key=self._spec.mfd_key)


@dataclass(frozen=True)
class GridModelDataset:
    """Data access layer for the gridded seismicity of an earthquake rupture forecast model.

    Does no calculations: PDFs and MFD branches are returned as found in the model files.

    Args:
        model: The model version.

    Attributes:
        crustal: Crustal grid (6 MFD branches).
        slab: Intraslab grid (3 MFD branches).
        interface_lo_mag: Interface grid, M5-7 (3 MFD branches).
        interface_hi_mag: Interface grid, M7-8, with a single uniform PDF (3 MFD branches).

    Examples:
        >>> from parserf_ak import Declustering, FaultModel, GridModelDataset, Smoothing
        >>> ds = GridModelDataset(FaultModel.NSHMP_2023_AK)
        >>> ds.crustal.pdf(Declustering.GK, Smoothing.ADAPTIVE)
        ...
        >>> for branch in ds.crustal.mfd_branches:
        ...     print(branch.id, branch.weight, branch.params["b"])
    """

    model: FaultModel

    @cached_property
    def _model_root(self) -> Path:
        return Path(__file__).parent / "data" / "RawData" / _VERSION_MAP[self.model]

    def _view(self, name: str) -> GridView:
        return GridView(self._model_root, _GRID_SPECS[name])

    @cached_property
    def crustal(self) -> GridView:
        return self._view("crustal")

    @cached_property
    def slab(self) -> GridView:
        return self._view("slab")

    @cached_property
    def interface_lo_mag(self) -> GridView:
        return self._view("interface_lo_mag")

    @cached_property
    def interface_hi_mag(self) -> GridView:
        return self._view("interface_hi_mag")
