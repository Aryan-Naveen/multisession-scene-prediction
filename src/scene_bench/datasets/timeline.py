"""Ground-truth scene timelines shared by dataset adapters."""

from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from types import MappingProxyType


@dataclass(frozen=True)
class Object:
    """A tracked object instance with a stable ID."""

    id: str
    label: str
    position_xyz: tuple[float, float, float] 
    room_id: str | None = None



@dataclass(frozen=True)
class Snapshot:
    """Object arrangements at one timestamp, expressed in minutes."""

    time_minutes: float
    objects: tuple[Object, ...]

    def __post_init__(self) -> None:
        if not isfinite(self.time_minutes):
            raise ValueError("Snapshot time must be finite.")
        object.__setattr__(self, "objects", tuple(self.objects))


@dataclass(frozen=True)
class SceneTimeline:
    """Ordered ground-truth snapshots for one scene."""

    scene_id: str
    objects: Mapping[str, Object]
    snapshots: tuple[Snapshot, ...]
    _times: tuple[float, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        snapshots = tuple(self.snapshots)
        if not snapshots:
            raise ValueError("A timeline must contain at least one snapshot.")

        times = tuple(snapshot.time_minutes for snapshot in snapshots)
        if any(previous > current for previous, current in zip(times, times[1:])):
            raise ValueError("Snapshots must be ordered by time.")

        object.__setattr__(self, "objects", MappingProxyType(dict(self.objects)))
        object.__setattr__(self, "snapshots", snapshots)
        object.__setattr__(self, "_times", times)

    def snapshot_at(self, time_minutes: float) -> Snapshot:
        """Return the latest snapshot at or before the requested time.

        The last snapshot wins when timestamps repeat. Queries before the first
        recorded state raise LookupError.
        """
        if not isfinite(time_minutes):
            raise ValueError("Query time must be finite.")

        index = bisect_right(self._times, time_minutes) - 1
        if index < 0:
            raise LookupError(f"No snapshot exists at or before minute {time_minutes}.")

        return self.snapshots[index]
