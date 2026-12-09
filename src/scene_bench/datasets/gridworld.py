"""Synthetic gridworld whose object placements depend on a hidden mood.

A spec (e.g. ``configs/gridworld/three_moods.json``) fixes the grid, its rooms
and the doorways between them, a few pieces of fixed furniture, the movable
objects and the moods. Each mood
gives every movable object a distribution over grid cells. At every visit a
mood is drawn from the mood weights, then each movable object is placed in one
cell drawn from that mood's distribution for it. With ``mood_persistence`` p, a
visit instead keeps the previous visit's mood with probability p (across days
too); p = 0, the default, draws every visit independently. The weights stay the
long-run share of each mood either way. A generated day
therefore has one snapshot per visit time.

Coordinates: cell (col, row), col to the right and row downward, as drawn.
Continuous grid units put cell (c, r) on [c, c+1) x [r, r+1); means of
placement distributions use these units. A point (u, v) maps to world xyz
(u * cell_m, 0, v * cell_m), matching HOMER's y-up frame; an object in a cell
sits at the cell's center, and furniture at its footprint's center.

Walls separate cells of different rooms except across a door. A robot walks
between 4-adjacent cells that no wall separates and that hold no furniture;
objects may still be placed on furniture cells.

To try another placement model, implement ``PlacementDistribution`` and
register a parser in ``PLACEMENT_TYPES`` under the name the config's
``"type"`` field uses.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from random import Random
from types import MappingProxyType
from typing import Protocol

from .timeline import Object, SceneTimeline, Snapshot

DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "gridworld" / "three_moods.json"

Cell = tuple[int, int]


@dataclass(frozen=True)
class Rect:
    """Cells x..x+width-1 by y..y+height-1."""

    x: int
    y: int
    width: int
    height: int

    def contains(self, cell: Cell) -> bool:
        col, row = cell
        return self.x <= col < self.x + self.width and self.y <= row < self.y + self.height

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.width / 2, self.y + self.height / 2)


@dataclass(frozen=True)
class Grid:
    width: int
    height: int
    cell_m: float

    def cells(self) -> tuple[Cell, ...]:
        """Every cell, row by row. Placement weights use this order."""
        return tuple((col, row) for row in range(self.height) for col in range(self.width))

    def xyz(self, point: tuple[float, float]) -> tuple[float, float, float]:
        """World position of a point in continuous grid units."""
        return (point[0] * self.cell_m, 0.0, point[1] * self.cell_m)


@dataclass(frozen=True)
class Room:
    id: str
    rect: Rect


@dataclass(frozen=True)
class FixedObject:
    """Furniture that never moves, occupying a footprint of cells."""

    id: str
    label: str
    rect: Rect


@dataclass(frozen=True)
class MovableObject:
    id: str
    label: str


class PlacementDistribution(Protocol):
    def cell_weights(self, grid: Grid) -> Sequence[float]:
        """Nonnegative, unnormalized weight of each cell, in ``grid.cells()`` order."""


@dataclass(frozen=True)
class GaussianComponent:
    mean: tuple[float, float]  # Continuous grid units.
    sigma: float  # Isotropic, in cells.
    weight: float = 1.0


@dataclass(frozen=True)
class GaussianMixture:
    """Isotropic Gaussian mixture evaluated at cell centers, truncated to the grid."""

    components: tuple[GaussianComponent, ...]

    def cell_weights(self, grid: Grid) -> tuple[float, ...]:
        def density(col: int, row: int) -> float:
            return sum(
                k.weight
                * math.exp(-((col + 0.5 - k.mean[0]) ** 2 + (row + 0.5 - k.mean[1]) ** 2) / (2 * k.sigma**2))
                / (2 * math.pi * k.sigma**2)
                for k in self.components
            )

        return tuple(density(col, row) for col, row in grid.cells())


@dataclass(frozen=True)
class Mood:
    id: str
    weight: float
    placements: Mapping[str, PlacementDistribution]  # Movable object id -> distribution.


@dataclass(frozen=True)
class GridworldSpec:
    name: str
    grid: Grid
    rooms: tuple[Room, ...]
    fixed_objects: tuple[FixedObject, ...]
    objects: tuple[MovableObject, ...]
    moods: tuple[Mood, ...]
    doors: frozenset[frozenset[Cell]] = frozenset()  # Pairs of adjacent cells in different rooms.
    mood_persistence: float = 0.0  # Chance a visit keeps the previous visit's mood.
    _room_of: Mapping[Cell, str] = field(init=False, repr=False, compare=False)
    _blocked: frozenset[Cell] = field(init=False, repr=False, compare=False)
    _probabilities: Mapping[tuple[str, str], tuple[float, ...]] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        cells = self.grid.cells()
        room_of = {}
        for cell in cells:
            containing = [room.id for room in self.rooms if room.rect.contains(cell)]
            if len(containing) != 1:
                raise ValueError(f"Cell {cell} lies in {len(containing)} rooms; rooms must tile the grid.")
            room_of[cell] = containing[0]

        for fixed in self.fixed_objects:
            corners = ((fixed.rect.x, fixed.rect.y), (fixed.rect.x + fixed.rect.width - 1, fixed.rect.y + fixed.rect.height - 1))
            if any(corner not in room_of for corner in corners):
                raise ValueError(f"Fixed object {fixed.id!r} extends past the grid.")

        for door in self.doors:
            a, b = sorted(door) if len(door) == 2 else (None, None)
            if a not in room_of or b not in room_of or abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1 \
                    or room_of[a] == room_of[b]:
                raise ValueError(f"Door {sorted(door)} must join two adjacent cells in different rooms.")

        ids = [o.id for o in (*self.fixed_objects, *self.objects)]
        if len(set(ids)) != len(ids):
            raise ValueError("Object ids must be distinct.")
        if not self.moods or any(mood.weight <= 0 for mood in self.moods):
            raise ValueError("Supply at least one mood, each with a positive weight.")
        if not 0 <= self.mood_persistence < 1:
            raise ValueError("Mood persistence must be in [0, 1).")

        probabilities = {}
        for mood in self.moods:
            for obj in self.objects:
                if obj.id not in mood.placements:
                    raise ValueError(f"Mood {mood.id!r} has no placement for {obj.id!r}.")
                weights = mood.placements[obj.id].cell_weights(self.grid)
                total = sum(weights)
                if len(weights) != len(cells) or total <= 0 or min(weights) < 0:
                    raise ValueError(f"Mood {mood.id!r} gives {obj.id!r} invalid cell weights.")
                probabilities[mood.id, obj.id] = tuple(w / total for w in weights)

        object.__setattr__(self, "_room_of", MappingProxyType(room_of))
        object.__setattr__(self, "_probabilities", MappingProxyType(probabilities))
        object.__setattr__(
            self, "_blocked", frozenset(c for f in self.fixed_objects for c in cells if f.rect.contains(c))
        )

        walkable = self.walkable_cells
        if not walkable:
            raise ValueError("The grid has no walkable cell.")
        reached, frontier = {walkable[0]}, [walkable[0]]
        while frontier:
            for nxt in self.steps(frontier.pop()):
                if nxt not in reached:
                    reached.add(nxt)
                    frontier.append(nxt)
        if len(reached) != len(walkable):
            raise ValueError("Every walkable cell must be reachable; add doors between rooms.")

    @property
    def room_ids(self) -> tuple[str, ...]:
        return tuple(sorted(room.id for room in self.rooms))

    def room_at(self, cell: Cell) -> str:
        return self._room_of[cell]

    def is_wall(self, a: Cell, b: Cell) -> bool:
        """Whether a wall separates two adjacent cells."""
        return self._room_of[a] != self._room_of[b] and frozenset((a, b)) not in self.doors

    @property
    def walkable_cells(self) -> tuple[Cell, ...]:
        return tuple(c for c in self.grid.cells() if c not in self._blocked)

    def steps(self, cell: Cell) -> tuple[Cell, ...]:
        """Walkable cells one step from ``cell`` with no wall between."""
        col, row = cell
        return tuple(
            n for n in ((col + 1, row), (col - 1, row), (col, row + 1), (col, row - 1))
            if n in self._room_of and n not in self._blocked and not self.is_wall(cell, n)
        )

    def cell_probabilities(self, mood_id: str, object_id: str) -> tuple[float, ...]:
        """P(cell | mood, object), in ``grid.cells()`` order."""
        return self._probabilities[mood_id, object_id]


@dataclass(frozen=True)
class GridworldDay:
    timeline: SceneTimeline
    moods: tuple[str, ...]  # moods[i] generated timeline.snapshots[i].


def generate_gridworld_day(
    spec: GridworldSpec,
    *,
    scene_id: str,
    visit_times: Sequence[float],
    seed: int,
    previous_mood: str | None = None,
) -> GridworldDay:
    """Draw a mood and a placement of every movable object at each visit time.

    Pass the visit times in chronological order. Fixed objects appear in every
    snapshot at the same position. ``previous_mood`` is the mood of the visit
    before this day's first, for ``mood_persistence``.
    """
    if not visit_times:
        raise ValueError("Supply at least one visit time.")
    rng = Random(seed)
    cells = spec.grid.cells()
    mood_ids = [mood.id for mood in spec.moods]
    mood_weights = [mood.weight for mood in spec.moods]

    fixed = tuple(
        Object(
            id=f.id,
            label=f.label,
            position_xyz=spec.grid.xyz(f.rect.center),
            room_id=spec.room_at((f.rect.x, f.rect.y)),
        )
        for f in spec.fixed_objects
    )

    snapshots, moods = [], []
    for time_minutes in visit_times:
        if previous_mood is not None and spec.mood_persistence > 0 and rng.random() < spec.mood_persistence:
            mood = previous_mood
        else:
            mood = rng.choices(mood_ids, weights=mood_weights)[0]
        previous_mood = mood
        placed = []
        for obj in spec.objects:
            col, row = rng.choices(cells, weights=spec.cell_probabilities(mood, obj.id))[0]
            placed.append(
                Object(
                    id=obj.id,
                    label=obj.label,
                    position_xyz=spec.grid.xyz((col + 0.5, row + 0.5)),
                    room_id=spec.room_at((col, row)),
                )
            )
        snapshots.append(Snapshot(time_minutes=time_minutes, objects=fixed + tuple(placed)))
        moods.append(mood)

    catalog = {obj.id: obj for obj in snapshots[0].objects}
    timeline = SceneTimeline(scene_id=scene_id, objects=catalog, snapshots=tuple(snapshots))
    return GridworldDay(timeline=timeline, moods=tuple(moods))


def cell_of(spec: GridworldSpec, obj: Object) -> Cell:
    """The grid cell holding an object's position."""
    x, _, z = obj.position_xyz
    return (int(x / spec.grid.cell_m), int(z / spec.grid.cell_m))


# ---- Loading a spec from JSON ----


def _rect(raw: Sequence[int]) -> Rect:
    x, y, width, height = raw
    return Rect(x, y, width, height)


def _gaussian_mixture(raw: Mapping) -> GaussianMixture:
    return GaussianMixture(
        tuple(
            GaussianComponent(mean=tuple(k["mean"]), sigma=float(k["sigma"]), weight=float(k.get("weight", 1.0)))
            for k in raw["components"]
        )
    )


PLACEMENT_TYPES: dict[str, Callable[[Mapping], PlacementDistribution]] = {
    "gaussian_mixture": _gaussian_mixture,
}


def _placement(raw: Mapping) -> PlacementDistribution:
    kind = raw.get("type", "gaussian_mixture")
    if kind not in PLACEMENT_TYPES:
        raise ValueError(f"Unknown placement type {kind!r}. Choose from {', '.join(PLACEMENT_TYPES)}.")
    return PLACEMENT_TYPES[kind](raw)


def load_gridworld_spec(path: str | Path = DEFAULT_CONFIG) -> GridworldSpec:
    """Read a gridworld spec, e.g. ``configs/gridworld/three_moods.json``."""
    raw = json.loads(Path(path).read_text())
    return GridworldSpec(
        name=raw["name"],
        grid=Grid(int(raw["grid"]["width"]), int(raw["grid"]["height"]), float(raw["grid"]["cell_m"])),
        rooms=tuple(Room(r["id"], _rect(r["rect"])) for r in raw["rooms"]),
        fixed_objects=tuple(
            FixedObject(f["id"], f.get("label", f["id"]), _rect(f["rect"])) for f in raw.get("fixed_objects", ())
        ),
        objects=tuple(MovableObject(o["id"], o.get("label", o["id"])) for o in raw["objects"]),
        doors=frozenset(frozenset(tuple(c) for c in door) for door in raw.get("doors", ())),
        mood_persistence=float(raw.get("mood_persistence", 0.0)),
        moods=tuple(
            Mood(
                id=m["id"],
                weight=float(m.get("weight", 1.0)),
                placements=MappingProxyType({oid: _placement(p) for oid, p in m["placements"].items()}),
            )
            for m in raw["moods"]
        ),
    )
