"""Dataset-agnostic representation of a scene graph evolving over a session."""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from typing import Iterator


@dataclass(frozen=True)
class SceneNode:
    id: int
    class_name: str
    category: str
    properties: tuple[str, ...] = ()
    states: tuple[str, ...] = ()


@dataclass(frozen=True, order=True)
class SceneEdge:
    src: int
    relation: str  # e.g. "INSIDE", "ON", "CLOSE"
    dst: int


@dataclass(frozen=True)
class SceneGraph:
    nodes: dict[int, SceneNode]
    edges: frozenset[SceneEdge]

    def edges_from(self, node_id: int, relation: str | None = None) -> list[SceneEdge]:
        return [e for e in self.edges if e.src == node_id and (relation is None or e.relation == relation)]

    def nodes_by_class(self, class_name: str) -> list[SceneNode]:
        return [n for n in self.nodes.values() if n.class_name == class_name]

    def placements(self) -> dict[int, frozenset[SceneEdge]]:
        """Each node's placement: its outgoing support/containment edges.

        Proximity relations (e.g. CLOSE) are excluded; they change whenever
        the agent walks past and do not describe where an object is.
        """
        out: dict[int, set[SceneEdge]] = {}
        for e in self.edges:
            if e.relation in PLACEMENT_RELATIONS:
                out.setdefault(e.src, set()).add(e)
        return {k: frozenset(v) for k, v in out.items()}


PLACEMENT_RELATIONS = frozenset({"INSIDE", "ON"})


@dataclass(frozen=True)
class PlacementChange:
    node_id: int
    before: frozenset[SceneEdge]
    after: frozenset[SceneEdge]


def placement_changes(before: SceneGraph, after: SceneGraph) -> list[PlacementChange]:
    """Nodes whose placement differs between two snapshots, sorted by id."""
    pb, pa = before.placements(), after.placements()
    empty: frozenset[SceneEdge] = frozenset()
    return [
        PlacementChange(nid, pb.get(nid, empty), pa.get(nid, empty))
        for nid in sorted(pb.keys() | pa.keys())
        if pb.get(nid, empty) != pa.get(nid, empty)
    ]


@dataclass(frozen=True)
class Transition:
    """The change between two consecutive snapshots and the activity that caused it."""

    start_time: float
    end_time: float
    activity: str | None
    activity_coarse: str | None
    before: SceneGraph
    after: SceneGraph

    @property
    def added_edges(self) -> frozenset[SceneEdge]:
        return self.after.edges - self.before.edges

    @property
    def removed_edges(self) -> frozenset[SceneEdge]:
        return self.before.edges - self.after.edges


@dataclass
class SceneTimeline:
    """A sequence of scene graph snapshots with timestamps.

    ``activities[i]`` is the activity performed between ``times[i]`` and
    ``times[i + 1]``, so ``len(activities) == len(graphs) - 1``.
    Times are in minutes from midnight.
    """

    times: list[float]
    graphs: list[SceneGraph]
    activities: list[str | None]
    activities_coarse: list[str | None]
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.graphs)
        if len(self.times) != n:
            raise ValueError(f"{len(self.times)} times but {n} graphs")
        if len(self.activities) != max(n - 1, 0) or len(self.activities_coarse) != max(n - 1, 0):
            raise ValueError(f"expected {n - 1} activities for {n} graphs")
        if any(a > b for a, b in zip(self.times, self.times[1:])):
            raise ValueError("times must be non-decreasing")

    def __len__(self) -> int:
        return len(self.graphs)

    def __getitem__(self, i: int) -> tuple[float, SceneGraph]:
        return self.times[i], self.graphs[i]

    def __iter__(self) -> Iterator[tuple[float, SceneGraph]]:
        return iter(zip(self.times, self.graphs))

    @property
    def start_time(self) -> float:
        return self.times[0]

    @property
    def end_time(self) -> float:
        return self.times[-1]

    def scene_at(self, t: float) -> SceneGraph:
        """Most recent snapshot at or before time ``t``."""
        i = bisect.bisect_right(self.times, t) - 1
        if i < 0:
            raise ValueError(f"t={t} precedes timeline start {self.start_time}")
        return self.graphs[i]

    def transitions(self) -> Iterator[Transition]:
        for i in range(len(self.graphs) - 1):
            yield Transition(
                start_time=self.times[i],
                end_time=self.times[i + 1],
                activity=self.activities[i],
                activity_coarse=self.activities_coarse[i],
                before=self.graphs[i],
                after=self.graphs[i + 1],
            )
