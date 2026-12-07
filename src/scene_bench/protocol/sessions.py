"""Robot observations from sampled visits."""

from dataclasses import dataclass
from math import isfinite

from ..datasets.timeline import Object

XYZ = tuple[float, float, float]


@dataclass(frozen=True)
class Patch:
    """An axis-aligned box searched on a visit, in the timeline's xyz frame (inclusive bounds)."""

    id: str
    label: str
    min_xyz: XYZ
    max_xyz: XYZ

    def __post_init__(self) -> None:
        object.__setattr__(self, "min_xyz", tuple(float(v) for v in self.min_xyz))
        object.__setattr__(self, "max_xyz", tuple(float(v) for v in self.max_xyz))
        if len(self.min_xyz) != 3 or len(self.max_xyz) != 3:
            raise ValueError(f"Patch {self.id!r}: bounds must be xyz triples.")
        if any(not isfinite(v) for v in self.min_xyz + self.max_xyz):
            raise ValueError(f"Patch {self.id!r}: bounds must be finite.")
        if any(lo > hi for lo, hi in zip(self.min_xyz, self.max_xyz)):
            raise ValueError(f"Patch {self.id!r}: min_xyz must not exceed max_xyz.")

    def contains(self, xyz: XYZ) -> bool:
        return all(lo <= v <= hi for lo, v, hi in zip(self.min_xyz, xyz, self.max_xyz))


@dataclass(frozen=True)
class Session:
    """One observation at a single scene timestamp.

    Coverage is every object in an inspected room plus every object inside an inspected
    patch. A patch covers only its box: the rest of the room it sits in stays unobserved.
    A searched patch with no objects in it is still listed.
    """

    time_minutes: float
    inspected_room_ids: tuple[str, ...]
    observed_objects: tuple[Object, ...]
    inspected_patches: tuple[Patch, ...] = ()

    def __post_init__(self) -> None:
        if not isfinite(self.time_minutes):
            raise ValueError("Session time must be finite.")
        object.__setattr__(self, "inspected_room_ids", tuple(self.inspected_room_ids))
        object.__setattr__(self, "observed_objects", tuple(self.observed_objects))
        object.__setattr__(self, "inspected_patches", tuple(self.inspected_patches))

    @property
    def inspected_patch_ids(self) -> tuple[str, ...]:
        return tuple(patch.id for patch in self.inspected_patches)
