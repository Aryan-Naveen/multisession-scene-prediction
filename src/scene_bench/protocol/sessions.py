"""Robot observations from sampled visits."""

from dataclasses import dataclass
from math import isfinite

from ..datasets.timeline import Object


@dataclass(frozen=True)
class Session:
    """One observation of any number of rooms at a single scene timestamp."""

    time_minutes: float
    inspected_room_ids: tuple[str, ...]
    observed_objects: tuple[Object, ...]

    def __post_init__(self) -> None:
        if not isfinite(self.time_minutes):
            raise ValueError("Session time must be finite.")
        object.__setattr__(self, "inspected_room_ids", tuple(self.inspected_room_ids))
        object.__setattr__(self, "observed_objects", tuple(self.observed_objects))