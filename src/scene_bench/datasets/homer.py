"""Loader for the HOMER+ dataset (https://github.com/Maithili/HOMER_PLUS).

Layout: ``<root>/Household{A,B,C}/routines_{train,test}/NNN.json``. Each day
file holds ``times`` (minutes from midnight), ``graphs`` (VirtualHome-style
``{"nodes": [...], "edges": [...]}``), and ``activities`` /
``activities_coarse`` (one per transition between consecutive graphs).
"""

from __future__ import annotations

import json
from pathlib import Path

from .timeline import SceneEdge, SceneGraph, SceneNode, SceneTimeline

DEFAULT_ROOT = Path(__file__).resolve().parents[3] / "data" / "HOMER_PLUS"


def _parse_graph(raw: dict, node_cache: dict[tuple, SceneNode]) -> SceneGraph:
    nodes = {}
    for n in raw["nodes"]:
        node = SceneNode(
            id=n["id"],
            class_name=n["class_name"],
            category=n["category"],
            properties=tuple(n.get("properties") or ()),
            states=tuple(n.get("states") or ()),
        )
        # Nodes rarely change between snapshots; share identical instances.
        node = node_cache.setdefault(
            (node.id, node.class_name, node.category, node.properties, node.states), node
        )
        nodes[node.id] = node
    edges = frozenset(SceneEdge(e["from_id"], e["relation_type"], e["to_id"]) for e in raw["edges"])
    return SceneGraph(nodes=nodes, edges=edges)


def _metadata_from_path(path: Path) -> dict:
    meta = {"source": "HOMER+", "path": str(path), "day": path.stem}
    split_dir = path.parent.name  # routines_train / routines_test
    if split_dir.startswith("routines_"):
        meta["split"] = split_dir.removeprefix("routines_")
    if path.parent.parent.name.startswith("Household"):
        meta["household"] = path.parent.parent.name
    return meta


def load_homer_day(path: str | Path) -> SceneTimeline:
    """Load one HOMER+ day file (e.g. ``HouseholdA/routines_train/000.json``)."""
    path = Path(path)
    with path.open() as f:
        raw = json.load(f)

    node_cache: dict[tuple, SceneNode] = {}
    graphs = [_parse_graph(g, node_cache) for g in raw["graphs"]]
    return SceneTimeline(
        times=[float(t) for t in raw["times"]],
        graphs=graphs,
        activities=list(raw["activities"]),
        activities_coarse=list(raw["activities_coarse"]),
        metadata=_metadata_from_path(path),
    )


def homer_day_paths(
    household: str = "HouseholdA", split: str = "train", root: str | Path = DEFAULT_ROOT
) -> list[Path]:
    """Sorted day files for a household/split."""
    return sorted((Path(root) / household / f"routines_{split}").glob("*.json"))
