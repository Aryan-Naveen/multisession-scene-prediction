"""Loader for HOMER+ (https://github.com/Maithili/HOMER_PLUS) with 3D positions.

HOMER+ itself has no geometry. Each day was staged in a VirtualHome apartment
(see the homer-virtualhome repo), which gives every object a position at every
snapshot. Two files per day are read:

    data/HOMER_PLUS/HouseholdA/routines_train/000.json        HOMER+ day (times, rooms)
    data/HOMER_PLUS_xyz/HouseholdA/train/000/positions.json   staged positions

Each snapshot lists every object, movable and fixed (furniture, appliances),
with its position (bounding-box center in meters, VirtualHome world frame,
y up) and the HOMER+ room it is in. Rooms are not objects. An object that is
outside the house at a snapshot (e.g. mail before it is brought in) is absent
from that snapshot.
"""

from __future__ import annotations

import json
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path

from .timeline import Object, SceneTimeline, Snapshot

DATA = Path(__file__).resolve().parents[3] / "data"
DEFAULT_ROOT = DATA / "HOMER_PLUS"
DEFAULT_XYZ_ROOT = DATA / "HOMER_PLUS_xyz"

ROOM = "Rooms"


def load_homer_day(path: str | Path, xyz_root: str | Path = DEFAULT_XYZ_ROOT) -> SceneTimeline:
    """Load one HOMER+ day, e.g. ``data/HOMER_PLUS/HouseholdA/routines_train/000.json``."""
    path = Path(path)
    scene_id = _scene_id(path)
    graphs = json.loads(path.read_text())["graphs"]
    staged = json.loads((Path(xyz_root) / scene_id / "positions.json").read_text())
    if len(staged["snapshots"]) != len(graphs):
        raise ValueError(f"{scene_id}: {len(graphs)} HOMER+ snapshots but {len(staged['snapshots'])} staged")

    room_ids = {str(n["id"]) for n in graphs[0]["nodes"] if n["category"] == ROOM}
    labels = {node_id: node["label"] for node_id, node in staged["nodes"].items()}
    snapshots = []
    for graph, staged_snapshot in zip(graphs, staged["snapshots"]):
        room_of = _rooms(graph)
        objects = [
            Object(id=node_id, label=labels[node_id], position_xyz=tuple(xyz), room_id=room_of.get(node_id))
            for node_id, xyz in staged_snapshot["positions"].items()
            if xyz is not None and node_id not in room_ids
        ]
        snapshots.append(Snapshot(time_minutes=staged_snapshot["time"], objects=objects))

    # Timeline-level catalog: each object as it first appears.
    first_seen: dict[str, Object] = {}
    for snapshot in snapshots:
        for obj in snapshot.objects:
            first_seen.setdefault(obj.id, obj)
    return SceneTimeline(scene_id=scene_id, objects=first_seen, snapshots=tuple(snapshots))


def homer_day_paths(household: str = "HouseholdA", split: str = "train", root: str | Path = DEFAULT_ROOT) -> list[Path]:
    """Sorted day files for one household and split ("train" or "test")."""
    return sorted(Path(root, household, f"routines_{split}").glob("*.json"))


def homer_room_ids(path: str | Path) -> tuple[str, ...]:
    """Sorted names of the HOMER+ rooms in one day file, e.g. ("bathroom", "bedroom", ...)."""
    graphs = json.loads(Path(path).read_text())["graphs"]
    return tuple(sorted(n["class_name"] for n in graphs[0]["nodes"] if n["category"] == ROOM))


@dataclass(frozen=True)
class Placement:
    """Where HOMER+ puts an object: its most specific support or container, and its room.

    The relation is dropped, so "on" and "inside" the same furnishing compare equal.
    """

    support_id: str | None  # node id of the furnishing (or object) it is ON or INSIDE
    support_label: str | None
    room_id: str | None


@dataclass(frozen=True)
class PlacementTimeline:
    """HOMER+ placements per snapshot of one day, in the same order as the staged snapshots."""

    times: tuple[float, ...]
    placements: tuple[dict[str, Placement], ...]

    def at(self, time_minutes: float) -> dict[str, Placement]:
        """Placements at the latest snapshot at or before the time (as SceneTimeline.snapshot_at)."""
        index = bisect_right(self.times, time_minutes) - 1
        if index < 0:
            raise LookupError(f"No snapshot exists at or before minute {time_minutes}.")
        return self.placements[index]


def load_homer_placements(path: str | Path, xyz_root: str | Path = DEFAULT_XYZ_ROOT) -> PlacementTimeline:
    """Support/container and room of every object at every snapshot of one HOMER+ day.

    Times come from the staged positions so they match ``load_homer_day``. CLOSE edges are
    ignored, and a support that is an ancestor of another support (e.g. the cupboard when an
    object is INSIDE a box INSIDE that cupboard, or a repeated room edge) is redundant.
    """
    path = Path(path)
    graphs = json.loads(path.read_text())["graphs"]
    staged = json.loads((Path(xyz_root) / _scene_id(path) / "positions.json").read_text())
    if len(staged["snapshots"]) != len(graphs):
        raise ValueError(f"{_scene_id(path)}: {len(graphs)} HOMER+ snapshots but {len(staged['snapshots'])} staged")
    return PlacementTimeline(
        times=tuple(s["time"] for s in staged["snapshots"]),
        placements=tuple(_placements(graph) for graph in graphs),
    )


def _placements(graph: dict) -> dict[str, Placement]:
    nodes = {n["id"]: n for n in graph["nodes"]}
    rooms = {i for i, n in nodes.items() if n["category"] == ROOM}
    parents: dict[int, set[int]] = {}
    for e in graph["edges"]:
        if e["relation_type"] in ("ON", "INSIDE") and e["to_id"] in nodes:
            parents.setdefault(e["from_id"], set()).add(e["to_id"])

    def ancestors(node: int) -> set[int]:
        seen, stack = set(), list(parents.get(node, ()))
        while stack:
            current = stack.pop()
            if current not in seen:
                seen.add(current)
                stack.extend(parents.get(current, ()))
        return seen

    def room_of(node: int, depth: int = 0) -> int | None:
        direct = sorted(parents.get(node, set()) & rooms)
        if direct:
            return direct[0]
        for parent in sorted(parents.get(node, set()) - rooms):
            if depth < 8 and (room := room_of(parent, depth + 1)) is not None:
                return room
        return None

    result = {}
    for node_id in nodes:
        if node_id in rooms:
            continue
        supports = parents.get(node_id, set()) - rooms
        # Keep only the most specific supports: drop any that another support sits on or in.
        specific = sorted(s for s in supports if not any(s in ancestors(o) for o in supports if o != s))
        support = specific[0] if specific else None
        room = room_of(node_id)
        result[str(node_id)] = Placement(
            support_id=None if support is None else str(support),
            support_label=None if support is None else nodes[support]["class_name"],
            room_id=None if room is None else nodes[room]["class_name"],
        )
    return result


def _rooms(graph: dict) -> dict[str, str]:
    """Node id -> name of the HOMER+ room the node is INSIDE."""
    names = {n["id"]: n["class_name"] for n in graph["nodes"] if n["category"] == ROOM}
    return {str(e["from_id"]): names[e["to_id"]] for e in graph["edges"]
            if e["relation_type"] == "INSIDE" and e["to_id"] in names}


def _scene_id(path: Path) -> str:
    """Scene id from the path, e.g. HouseholdA/train/000."""
    split = path.parent.name.removeprefix("routines_")
    return f"{path.parent.parent.name}/{split}/{path.stem}"
