"""Robot observations from sampled visits."""

from dataclasses import dataclass
from math import isfinite

from ..datasets.timeline import Object


@dataclass(frozen=True)
class Session:
    """One observation of any number of rooms at a single scene timestamp.

    Room-level datasets (HOMER+) inspect whole rooms and leave the cell fields
    empty. Gridworld visits walk a ``trajectory`` of (col, row) cells and see
    ``visible_cells``; their ``inspected_room_ids`` are the rooms with at least
    one visible cell, which may be seen only in part.
    """

    time_minutes: float
    inspected_room_ids: tuple[str, ...]
    observed_objects: tuple[Object, ...]
    trajectory: tuple[tuple[int, int], ...] = ()
    visible_cells: tuple[tuple[int, int], ...] = ()  # Sorted.

    def __post_init__(self) -> None:
        if not isfinite(self.time_minutes):
            raise ValueError("Session time must be finite.")
        object.__setattr__(self, "inspected_room_ids", tuple(self.inspected_room_ids))
        object.__setattr__(self, "observed_objects", tuple(self.observed_objects))
        object.__setattr__(self, "trajectory", tuple(self.trajectory))
        object.__setattr__(self, "visible_cells", tuple(self.visible_cells))