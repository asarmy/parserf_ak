"""Single subduction interface section view objects of a rupture forecast."""

from __future__ import annotations

from functools import cached_property

import geopandas as gpd

from parserf_ak.models import (
    DeformationModel,
    InterfaceDataset,
    _InterfaceData,
    _InterfaceMfd,
)


class InterfaceSectionData:
    """Dataset-backed view of the attributes of an interface section or section group.

    Args:
        interface: The interface dataset backing this view.
        name: The group name (e.g., "Kenai"): its narrow, wide, and modeled sections.
        name2: The section name (e.g., "Kenai (geologic, narrow)"): that one section.

    Raises:
        ValueError: If both or neither of ``name`` and ``name2`` are given, or if the name is not
            found in the dataset.
    """

    def __init__(
        self, interface: InterfaceDataset, *, name: str | None = None, name2: str | None = None
    ) -> None:
        self._ids = interface.get_section_ids(name=name, name2=name2)
        self._tables = _InterfaceData(interface, ids=self._ids)
        sections = self._tables.sections
        self._name = sections["name"].iloc[0]
        self._name2 = sections["name2"].iloc[0] if len(self._ids) == 1 else None

    @property
    def ids(self) -> list[int]:
        """USGS source ids."""
        return list(self._ids)

    @property
    def name(self) -> str:
        """Group name."""
        return self._name

    @property
    def name2(self) -> str | None:
        """Section name, or None for a group of sections."""
        return self._name2

    @property
    def sections(self) -> gpd.GeoDataFrame:
        """One row per section, with the columns of the dataset's ``data.sections``."""
        return self._tables.sections


class InterfaceSectionMfd:
    """Dataset-backed view of the ruptures of an interface section or section group.

    Args:
        interface: The interface dataset backing this view.
        name: The group name (e.g., "Kenai").
        name2: The section name (e.g., "Kenai (geologic, narrow)").

    Raises:
        ValueError: If both or neither of ``name`` and ``name2`` are given, or if the name is not
            found in the dataset.
    """

    def __init__(
        self, interface: InterfaceDataset, *, name: str | None = None, name2: str | None = None
    ) -> None:
        ids = interface.get_section_ids(name=name, name2=name2)
        self._tables = _InterfaceMfd(interface, ids=ids)

    def ruptures(
        self,
        *,
        segmentation: str | None = None,
        deformation_model: DeformationModel | str | None = None,
        seismogenic_zone: str | None = None,
    ) -> gpd.GeoDataFrame:
        """Every rupture that includes any of the sections, one row per magnitude branch.

        ``name`` and ``name2`` name the rupture, which can span more sections than these. Columns,
        weights, and segmentation are as in the dataset's ``mfd.ruptures()``: ``1_seg``, ``2_seg``,
        and ``3_seg`` are alternative segmentations, not a count of sections rupturing together,
        and no weight is applied to ``rate``.

        Args:
            segmentation: Keep one of "1_seg", "2_seg", "3_seg"; None keeps all.
            deformation_model: Keep one deformation model; None keeps both.
            seismogenic_zone: Keep one of "narrow", "wide", "modeled"; None keeps all.

        Raises:
            ValueError: If an argument value is unknown.
        """
        return self._tables.ruptures(
            segmentation=segmentation,
            deformation_model=deformation_model,
            seismogenic_zone=seismogenic_zone,
        )


class InterfaceSection:
    """Thin facade over an interface section or section group.

    Exposes ``.data`` for attributes and geometry and ``.mfd`` for the ruptures.

    Args:
        interface: The interface dataset backing this view.
        name: The group name (e.g., "Kenai"): its narrow, wide, and modeled sections.
        name2: The section name (e.g., "Kenai (geologic, narrow)"): that one section.

    Raises:
        ValueError: If both or neither of ``name`` and ``name2`` are given, or if the name is not
            found in the dataset.

    Examples:
        >>> from parserf_ak import FaultModel, InterfaceDataset, InterfaceSection
        >>> interface = InterfaceDataset(FaultModel.NSHMP_2023_AK)
        >>> kenai = InterfaceSection(interface, name="Kenai")
        >>> kenai.data.ids
        [4822, 4842, 4862]
        >>> kenai.mfd.ruptures(segmentation="1_seg")
        ...
    """

    def __init__(
        self, interface: InterfaceDataset, *, name: str | None = None, name2: str | None = None
    ) -> None:
        interface.get_section_ids(name=name, name2=name2)
        self._interface = interface
        self._name = name
        self._name2 = name2

    def __repr__(self) -> str:
        if self._name is not None:
            given = f"name='{self._name}'"
        else:
            given = f"name2='{self._name2}'"
        return f"InterfaceSection(fault_model={self._interface.model.name}, {given})"

    @cached_property
    def data(self) -> InterfaceSectionData:
        """Attributes and geometry."""
        return InterfaceSectionData(self._interface, name=self._name, name2=self._name2)

    @cached_property
    def mfd(self) -> InterfaceSectionMfd:
        """Ruptures."""
        return InterfaceSectionMfd(self._interface, name=self._name, name2=self._name2)
