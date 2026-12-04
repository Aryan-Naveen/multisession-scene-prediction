"""Command-line entry point: ``scene-bench <command> ...``."""

from __future__ import annotations

import argparse
import math
import sys

from scene_bench.datasets.homer import load_homer_day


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="scene-bench")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("inspect", help="list objects whose position changed between two times")
    p.add_argument("path", help="HOMER+ day file, e.g. data/HOMER_PLUS/HouseholdA/routines_train/000.json")
    p.add_argument("t1", type=parse_time, help="first time, HH:MM or minutes from midnight")
    p.add_argument("t2", type=parse_time, help="second time, HH:MM or minutes from midnight")
    p.set_defaults(func=inspect)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
