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


def _rooms(graph: dict) -> dict[str, str]:
    """Node id -> name of the HOMER+ room the node is INSIDE."""
    names = {n["id"]: n["class_name"] for n in graph["nodes"] if n["category"] == ROOM}
    return {str(e["from_id"]): names[e["to_id"]] for e in graph["edges"]
            if e["relation_type"] == "INSIDE" and e["to_id"] in names}


def _scene_id(path: Path) -> str:
    """Scene id from the path, e.g. HouseholdA/train/000."""
    split = path.parent.name.removeprefix("routines_")
    return f"{path.parent.parent.name}/{split}/{path.stem}"
