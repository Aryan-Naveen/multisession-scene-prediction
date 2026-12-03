"""Command-line entry point: ``python -m scene_bench.cli <command> ...``."""

from __future__ import annotations

import argparse
import bisect
import sys

from scene_bench.datasets.homer import load_homer_day
from scene_bench.datasets.timeline import SceneEdge, SceneGraph, placement_changes


def parse_time(s: str) -> float:
    """Minutes from midnight, given as ``HH:MM`` or a plain number of minutes."""
    try:
        if ":" in s:
            h, m = s.split(":")
            return int(h) * 60 + float(m)
        return float(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid time {s!r}: use HH:MM or minutes") from None


def fmt_time(t: float) -> str:
    h, m = divmod(round(t), 60)
    return f"{h:02d}:{m:02d}"


def fmt_node(graph: SceneGraph, node_id: int) -> str:
    node = graph.nodes.get(node_id)
    return f"{node.class_name}#{node_id}" if node else f"?#{node_id}"


def fmt_placement(graph: SceneGraph, edges: frozenset[SceneEdge]) -> str:
    if not edges:
        return "(nowhere)"
    # Rooms last, so the most specific location reads first.
    def key(e: SceneEdge) -> tuple:
        node = graph.nodes.get(e.dst)
        return (node is not None and node.category == "Rooms", e.relation, e.dst)

    return ", ".join(f"{e.relation} {fmt_node(graph, e.dst)}" for e in sorted(edges, key=key))


def cmd_inspect(args: argparse.Namespace) -> int:
    tl = load_homer_day(args.path)
    t1, t2 = args.t1, args.t2
    if t2 < t1:
        print(f"error: t2 ({fmt_time(t2)}) is before t1 ({fmt_time(t1)})", file=sys.stderr)
        return 2
    if t1 < tl.start_time:
        print(f"error: t1 ({fmt_time(t1)}) precedes day start {fmt_time(tl.start_time)}", file=sys.stderr)
        return 2

    i1 = bisect.bisect_right(tl.times, t1) - 1
    i2 = bisect.bisect_right(tl.times, t2) - 1
    g1, g2 = tl.graphs[i1], tl.graphs[i2]

    m = tl.metadata
    label = " ".join(str(m[k]) for k in ("household", "split", "day") if k in m) or str(args.path)
    print(f"{label}: {fmt_time(t1)} -> {fmt_time(t2)}  (snapshots {i1} @ {fmt_time(tl.times[i1])}"
          f" -> {i2} @ {fmt_time(tl.times[i2])})")

    acts = tl.activities_coarse if args.coarse else tl.activities
    seen: list[str] = []
    for a in acts[i1:i2]:
        if a is not None and (not seen or seen[-1] != a):
            seen.append(a)
    if seen:
        print("activities: " + " -> ".join(seen))

    changes = placement_changes(g1, g2)
    print(f"{len(changes)} placement(s) changed")
    if not changes:
        return 0
    rows = [(fmt_node(g2, c.node_id), fmt_placement(g1, c.before), fmt_placement(g2, c.after)) for c in changes]
    w0 = max(len(r[0]) for r in rows)
    w1 = max(len(r[1]) for r in rows)
    for name, before, after in rows:
        print(f"  {name:<{w0}}  {before:<{w1}}  ->  {after}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="scene_bench")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("inspect", help="show which object placements changed between two times in a day")
    p.add_argument("path", help="HOMER+ day file, e.g. data/HOMER_PLUS/HouseholdA/routines_train/000.json")
    p.add_argument("t1", type=parse_time, help="start time, HH:MM or minutes from midnight")
    p.add_argument("t2", type=parse_time, help="end time, HH:MM or minutes from midnight")
    p.add_argument("--coarse", action="store_true", help="list coarse activity labels")
    p.set_defaults(func=cmd_inspect)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
