"""Command-line entry point: ``scene-bench <command> ...``."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from scene_bench.datasets.homer import homer_room_ids, load_homer_day
from scene_bench.protocol.sampler import generate_sessions, generate_visit_plan


def parse_time(text: str) -> float:
    """Minutes from midnight, given as HH:MM or a number of minutes."""
    try:
        if ":" in text:
            hours, minutes = text.split(":")
            return int(hours) * 60 + float(minutes)
        return float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid time {text!r}: use HH:MM or minutes") from None


def format_time(minutes: float) -> str:
    hours, mins = divmod(round(minutes), 60)
    return f"{hours:02d}:{mins:02d}"


MOVE_THRESHOLD_M = 0.01  # positions closer than this count as unchanged


def format_place(obj) -> str:
    if obj is None:
        return "(outside)"
    x, y, z = obj.position_xyz
    return f"({x:6.2f}, {y:5.2f}, {z:6.2f}) {obj.room_id or ''}".rstrip()


def inspect(args: argparse.Namespace) -> int:
    """Print the objects whose position differs between two times of one day."""
    timeline = load_homer_day(args.path)
    try:
        before = {o.id: o for o in timeline.snapshot_at(args.t1).objects}
        after = {o.id: o for o in timeline.snapshot_at(args.t2).objects}
    except LookupError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    def moved(oid: str) -> bool:
        a, b = before.get(oid), after.get(oid)
        return (a is None) != (b is None) or (a is not None and math.dist(a.position_xyz, b.position_xyz) > MOVE_THRESHOLD_M)

    changed = sorted((oid for oid in before.keys() | after.keys() if moved(oid)), key=lambda oid: timeline.objects[oid].label)
    print(f"{timeline.scene_id}: {format_time(args.t1)} -> {format_time(args.t2)}, {len(changed)} object(s) moved")
    width = max((len(timeline.objects[oid].label) for oid in changed), default=0)
    for oid in changed:
        print(f"  {timeline.objects[oid].label:<{width}}  {format_place(before.get(oid))}  ->  {format_place(after.get(oid))}")
    return 0


def sample_sessions(args: argparse.Namespace) -> int:
    """Sample a reproducible visit trajectory for one day and summarize each visit."""
    timeline = load_homer_day(args.path)
    room_ids = homer_room_ids(args.path)
    plan = generate_visit_plan(room_ids=room_ids, seed=args.seed, full_visit_probability=args.full_visit_probability)

    start, end = timeline.snapshots[0].time_minutes, timeline.snapshots[-1].time_minutes
    outside = [(i, t) for i, (t, _) in enumerate(plan, 1) if not start <= t <= end]
    if outside:
        print(f"error: {timeline.scene_id} is recorded {format_time(start)}-{format_time(end)}, "
              f"but {len(outside)} visit(s) fall outside it:", file=sys.stderr)
        for i, t in outside:
            print(f"  visit {i} at {format_time(t)}", file=sys.stderr)
        return 2

    sessions = generate_sessions(timeline, plan)

    rows = [(format_time(s.time_minutes), ", ".join(s.inspected_room_ids) or "(none)", len(s.observed_objects))
            for s in sessions]
    width = max(len("INSPECTED ROOMS"), *(len(rooms) for _, rooms, _ in rows)) + 2
    print(f"{timeline.scene_id}  seed {args.seed}  {len(sessions)} visit(s)")
    print(f"{'TIME':<5}  {'INSPECTED ROOMS':<{width}}{'OBJECTS OBSERVED':>16}")
    for time, rooms, count in rows:
        print(f"{time:<5}  {rooms:<{width}}{count:>16}")

    if args.json:
        export = {
            "scene_id": timeline.scene_id,
            "source": str(args.path),
            "seed": args.seed,
            "full_visit_probability": args.full_visit_probability,
            "recorded_window_minutes": [start, end],
            "room_ids": list(room_ids),
            "sessions": [
                {
                    "time_minutes": s.time_minutes,
                    "time": format_time(s.time_minutes),
                    # Every inspected room is listed, even when nothing was observed in it.
                    "inspected_rooms": [
                        {
                            "room_id": room,
                            "objects": [
                                {"id": o.id, "label": o.label, "xyz": list(o.position_xyz)}
                                for o in s.observed_objects if o.room_id == room
                            ],
                        }
                        for room in s.inspected_room_ids
                    ],
                }
                for s in sessions
            ],
        }
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(export, indent=2) + "\n")
        print(f"wrote {args.json}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="scene-bench")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("inspect", help="list objects whose position changed between two times")
    p.add_argument("path", help="HOMER+ day file, e.g. data/HOMER_PLUS/HouseholdA/routines_train/000.json")
    p.add_argument("t1", type=parse_time, help="first time, HH:MM or minutes from midnight")
    p.add_argument("t2", type=parse_time, help="second time, HH:MM or minutes from midnight")
    p.set_defaults(func=inspect)

    p = commands.add_parser("sample-sessions", help="sample a reproducible observation trajectory for one day")
    p.add_argument("path", help="HOMER+ day file, e.g. data/HOMER_PLUS/HouseholdA/routines_train/000.json")
    p.add_argument("--seed", type=int, default=0, help="seed for the visit plan (default: 0)")
    p.add_argument("--full-visit-probability", type=float, default=0.2,
                   help="chance that a visit inspects every room (default: 0.2)")
    p.add_argument("--json", metavar="PATH", help="also write the trajectory with observed objects to PATH")
    p.set_defaults(func=sample_sessions)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
