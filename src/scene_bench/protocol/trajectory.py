"""Cell-level observation trajectories through a gridworld.

Each visit walks a path of 4-adjacent walkable cells. From every cell on the
path the robot sees the cells within ``sensor_radius`` (Chebyshev distance)
that are in the same room: walls block sight, furniture does not. A visit
stops as soon as it has seen its target fraction of the grid's cells.

The target is 1.0 with probability ``full_visit_probability`` and otherwise
uniform on [min_coverage, 1.0]. The default min_coverage of 1/8 is half of
one room in the four-room default spec.

Exploration starts at a uniformly random walkable cell and repeatedly walks a
shortest path to a cell that would reveal something new, chosen with weight
1 / distance**2, so paths stay local but vary from visit to visit.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from math import ceil
from random import Random

from ..datasets.gridworld import Cell, GridworldSpec, cell_of
from ..datasets.timeline import SceneTimeline
from .sampler import visit_times
from .sessions import Session


@dataclass(frozen=True)
class TrajectoryVisit:
    time_minutes: float
    target_coverage: float
    coverage: float  # Fraction of the grid's cells actually seen, at least the target.
    trajectory: tuple[Cell, ...]
    visible_cells: tuple[Cell, ...]  # Sorted.


class TrajectorySampler:
    """Walks one gridworld with a fixed sensor radius."""

    def __init__(self, spec: GridworldSpec, sensor_radius: int = 1) -> None:
        if sensor_radius < 0:
            raise ValueError("Sensor radius must be nonnegative.")
        self.spec = spec
        self.sensor_radius = sensor_radius
        self.num_cells = len(spec.grid.cells())
        cells = set(spec.grid.cells())
        r = sensor_radius
        self._view = {
            (col, row): frozenset(
                c for dc in range(-r, r + 1) for dr in range(-r, r + 1)
                if (c := (col + dc, row + dr)) in cells and spec.room_at(c) == spec.room_at((col, row))
            )
            for col, row in spec.walkable_cells
        }
        seeable = frozenset().union(*self._view.values())
        if len(seeable) != self.num_cells:
            unseen = sorted(cells - seeable)[:5]
            raise ValueError(f"No walkable cell sees {unseen}...; raise the sensor radius.")

    def view(self, cell: Cell) -> frozenset[Cell]:
        return self._view[cell]

    def walk(self, rng: Random, target_coverage: float) -> tuple[tuple[Cell, ...], frozenset[Cell]]:
        """Return a path and the cells it sees, covering at least the target fraction."""
        need = min(self.num_cells, ceil(target_coverage * self.num_cells))
        path = [rng.choice(self.spec.walkable_cells)]
        seen = set(self._view[path[0]])
        while len(seen) < need:
            distance, parent = self._shortest_paths(path[-1])
            candidates = [c for c in distance if not self._view[c] <= seen]
            goal = rng.choices(candidates, weights=[1 / distance[c] ** 2 for c in candidates])[0]
            for step in self._route(parent, goal):
                path.append(step)
                seen |= self._view[step]
                if len(seen) >= need:
                    break
        return tuple(path), frozenset(seen)

    def _shortest_paths(self, start: Cell) -> tuple[dict[Cell, int], dict[Cell, Cell]]:
        distance, parent, queue = {start: 0}, {}, deque([start])
        while queue:
            cell = queue.popleft()
            for nxt in self.spec.steps(cell):
                if nxt not in distance:
                    distance[nxt] = distance[cell] + 1
                    parent[nxt] = cell
                    queue.append(nxt)
        return distance, parent

    @staticmethod
    def _route(parent: dict[Cell, Cell], goal: Cell) -> list[Cell]:
        """Cells from just after the start to ``goal``."""
        route = [goal]
        while route[-1] in parent:
            route.append(parent[route[-1]])
        return route[-2::-1]


def generate_trajectory_plan(
    spec: GridworldSpec,
    *,
    seed: int,
    full_visit_probability: float = 0.2,
    min_coverage: float = 0.125,
    sensor_radius: int = 1,
    full_first_visit: bool = False,
) -> tuple[TrajectoryVisit, ...]:
    """Schedule visits with ``visit_times`` and walk a trajectory for each.

    Set full_first_visit to make the first visit see every cell regardless of
    its draw; later visits are unchanged for a given seed.
    """
    if not 0 <= full_visit_probability <= 1:
        raise ValueError("Full visit probability must be between zero and one.")
    if not 0 < min_coverage <= 1:
        raise ValueError("Minimum coverage must be in (0, 1].")
    rng = Random(seed)
    sampler = TrajectorySampler(spec, sensor_radius)
    plan = []
    for index, time_minutes in enumerate(visit_times(rng)):
        target = 1.0 if rng.random() < full_visit_probability else rng.uniform(min_coverage, 1.0)
        if full_first_visit and index == 0:
            target = 1.0
        trajectory, seen = sampler.walk(rng, target)
        plan.append(TrajectoryVisit(
            time_minutes, target, len(seen) / sampler.num_cells, trajectory, tuple(sorted(seen))
        ))
    return tuple(plan)


def generate_trajectory_sessions(
    spec: GridworldSpec, timeline: SceneTimeline, plan: Iterable[TrajectoryVisit]
) -> tuple[Session, ...]:
    """One session per visit, observing the objects whose cell the visit saw.

    Furniture counts as seen when the cell holding its center is seen.
    """
    sessions = []
    for visit in plan:
        visible = frozenset(visit.visible_cells)
        snapshot = timeline.snapshot_at(visit.time_minutes)
        sessions.append(
            Session(
                time_minutes=visit.time_minutes,
                inspected_room_ids=tuple(sorted({spec.room_at(c) for c in visible})),
                observed_objects=tuple(o for o in snapshot.objects if cell_of(spec, o) in visible),
                trajectory=visit.trajectory,
                visible_cells=visit.visible_cells,
            )
        )
    return tuple(sessions)
