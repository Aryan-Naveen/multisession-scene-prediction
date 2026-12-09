"""Plan visits and generate partial observations from scene timelines."""

from collections.abc import Iterable, Sequence
from math import floor, isfinite
from random import Random

from ..datasets.timeline import SceneTimeline
from .sessions import Session


def generate_visit_plan(
    *,
    room_ids: Sequence[str],
    seed: int,
    full_visit_probability: float = 0.2,
    full_first_visit: bool = False,
) -> tuple[tuple[float, tuple[str, ...]], ...]:
    """Schedule visits at fixed intervals and sample rooms for each visit.

    Missing schedule values are drawn once per plan: the first arrival from
    08:00–10:00, the inclusive cutoff from 18:00–20:00, and the interval
    from 90–150 minutes. Supply exact values to override those draws.

    Each visit independently has a chance of covering every room. Partial
    visits sample a nonempty proper subset. A one-room scene always has
    full coverage. Set full_first_visit to make the first visit cover every
    room regardless of that chance; later visits are unchanged for a given
    seed. Supply the known room IDs in a consistent order.
    """
    rng = Random(seed)
    first_arrival_minutes = rng.randint(8 * 60, 10 * 60)
    last_arrival_minutes = rng.randint(18 * 60, 20 * 60)
    interval_minutes = rng.randint(90, 150)

    if not isfinite(first_arrival_minutes) or not isfinite(last_arrival_minutes):
        raise ValueError("Arrival bounds must be finite.")
    if not isfinite(interval_minutes) or interval_minutes <= 0:
        raise ValueError("Arrival interval must be finite and positive.")
    if not 0 <= full_visit_probability <= 1:
        raise ValueError("Full visit probability must be between zero and one.")

    rooms = tuple(room_ids)
    if not rooms or len(set(rooms)) != len(rooms):
        raise ValueError("Supply a nonempty list of distinct room IDs.")

    span_minutes = last_arrival_minutes - first_arrival_minutes
    visit_count = floor(span_minutes / interval_minutes) + 1
    visit_plan: list[tuple[float, tuple[str, ...]]] = []
    for index in range(visit_count):
        arrival = first_arrival_minutes + index * interval_minutes
        inspected_room_ids = rooms
        if len(rooms) > 1 and rng.random() >= full_visit_probability:
            room_count = rng.randint(1, len(rooms) - 1)
            inspected_room_ids = tuple(rng.sample(rooms, room_count))
        if full_first_visit and index == 0:
            # Override after drawing, so later visits match the unforced plan.
            inspected_room_ids = rooms
        visit_plan.append((arrival, inspected_room_ids))
    return tuple(visit_plan)


def generate_sessions(
    timeline: SceneTimeline,
    visit_plan: Iterable[tuple[float, tuple[str, ...]]],
) -> tuple[Session, ...]:
    """Build one session per (time in minutes, inspected room IDs) entry.

    Pass visits in chronological order. Each visit uses the most recent
    snapshot at or before its timestamp. The plan can include any number
    of rooms, including an empty tuple or every room in the scene.
    """
    sessions: list[Session] = []
    for time_minutes, inspected_room_ids in visit_plan:
        snapshot = timeline.snapshot_at(time_minutes)
        inspected = frozenset(inspected_room_ids)
        observed_objects = tuple(
            obj for obj in snapshot.objects if obj.room_id in inspected
        )
        sessions.append(
            Session(
                time_minutes=time_minutes,
                inspected_room_ids=inspected_room_ids,
                observed_objects=observed_objects,
            )
        )
    return tuple(sessions)