"""Command-line entry point: ``scene-bench <command> ...``."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from scene_bench.benchmark import DATASETS, MODELS, evaluate, load_replay_days, run_benchmark
from scene_bench.datasets.gridworld import DEFAULT_CONFIG as DEFAULT_GRIDWORLD_CONFIG
from scene_bench.datasets.gridworld import load_gridworld_spec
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


def benchmark(args: argparse.Namespace) -> int:
    """Run one model over a household's days and print per-visit prior/posterior metrics."""
    result = run_benchmark(
        dataset=args.dataset,
        household=args.household,
        split=args.split,
        gridworld_config=args.config,
        world_seed=args.world_seed,
        min_coverage=args.min_coverage,
        sensor_radius=args.sensor_radius,
        model=args.model,
        seed=args.seed,
        max_days=args.max_days,
        move_threshold_m=args.move_threshold,
        output_dir=args.output,
    )

    def num(value: float | None) -> str:
        return "-" if value is None else f"{value:.2f}"

    columns = ("DAY", "VISIT", "TIME", "PHASE", "COVERAGE", "MOVE F1", "MOVER ERR", "MOVER HIT@3", "MOVERS")
    source = (f"gridworld {Path(args.config).stem}, world seed {args.world_seed}" if args.dataset == "gridworld"
              else f"Household{args.household} {args.split}")
    print(f"{args.model} on {source}, seed {args.seed}: "
          f"{len(result.days)} day(s), {len(result.visit_records)} visit(s) including initialization")
    rows = []
    for summary in result.summaries:
        time = format_time(result.visit_records[summary.visit_index].before.time_of_day_minutes)
        for phase in ("prior", "posterior"):
            metrics = getattr(summary, phase)
            cells = (summary.day_id, summary.visit_index, time, phase, num(metrics.all_objects.coverage),
                     num(metrics.movement.f1), num(metrics.movers.median_xyz_error),
                     num(metrics.movers.hit_at_k.get(3)), metrics.movers.num_scored)
            rows.append(tuple(str(c) for c in cells))
    # Size each column to its widest entry; DAY is left-aligned, numbers right-aligned.
    widths = [max(len(c), *(len(row[i]) for row in rows)) for i, c in enumerate(columns)]
    for row in (columns, *rows):
        print("  ".join(cell.ljust(w) if i == 0 else cell.rjust(w) for i, (cell, w) in enumerate(zip(row, widths))))
    if args.output:
        print(f"wrote {args.output}/visit_records.json, evaluation_rows.json, summaries.json")
    return 0


def render_gridworld(args: argparse.Namespace) -> int:
    """Write an interactive HTML player of the generated visits and each model's predictions."""
    from scene_bench.viz.gridworld import render_gridworld_html

    days = load_replay_days(
        dataset="gridworld",
        gridworld_config=args.config,
        world_seed=args.world_seed,
        seed=args.seed,
        max_days=args.days,
        full_visit_probability=args.full_visit_probability,
        min_coverage=args.min_coverage,
        sensor_radius=args.sensor_radius,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    from scene_bench.models.oracles import reference_models

    spec = load_gridworld_spec(args.config)
    movable = [o.id for o in spec.objects]  # The viewer scores these only; so does the joint NLL.
    results = {}
    for name in args.models:
        result = evaluate(name, days, spec=spec, scored_objects=movable)
        results[name] = (result.visit_records, result.evaluation_rows)
    references = {}
    for name, model in reference_models(spec, days, args.hit_radius).items():
        result = evaluate(model, days, scored_objects=movable)
        references[name] = (result.visit_records, result.evaluation_rows)
    out.write_text(render_gridworld_html(spec, days, results, references=references, hit_radius_m=args.hit_radius,
                                         move_threshold_m=args.move_threshold))
    print(f"wrote {out} ({len(days)} day(s), {sum(len(d.sessions) for d in days)} visit(s), "
          f"models: {', '.join(args.models)})")
    return 0


def experiment(args: argparse.Namespace) -> int:
    """Generate gridworld days, run the baselines, and write results, a report and the viewer."""
    from scene_bench.experiment import GridworldExperiment, run_gridworld_experiment

    settings = GridworldExperiment(
        config=str(args.config), world_seed=args.world_seed, seed=args.seed, days=args.days,
        full_visit_probability=args.full_visit_probability, min_coverage=args.min_coverage,
        sensor_radius=args.sensor_radius, models=tuple(args.models), hit_radius_m=args.hit_radius,
        move_threshold_m=args.move_threshold,
    )
    out = Path(args.out or f"runs/{Path(args.config).stem}-w{args.world_seed}-s{args.seed}")
    report = run_gridworld_experiment(settings, out)

    data = report["dataset"]
    print(f"{data['name']}: {data['days']} day(s), {data['visits']} visits, moods {data['mood_counts']}, "
          f"mean coverage {data['mean_coverage']:.0%} ({data['full_coverage_visits']} full)")
    print(f"pooled over scored visits; movable objects only; hit radius {args.hit_radius} m")

    def num(value, pct=True) -> str:
        return "-" if value is None else (f"{value:.0%}" if pct else f"{value:.2f}")

    columns = ("MODEL", "PHASE", "PRECISION", "RECALL", "MOVE F1", "HIT@1", "HIT@3", "MEDIAN ERR", "SCORED")
    rows = []
    for model, phases in [*report["models"].items(), *((f"[{n}]", v) for n, v in report["references"].items())]:
        for phase in ("prior", "posterior"):
            m = phases[phase]
            rows.append((model, phase, num(m["precision"]), num(m["recall"]), num(m["f1"]), num(m["hit1"]),
                         num(m["hit3"]), num(m["error"], pct=False), str(m["n"])))
    widths = [max(len(c), *(len(r[i]) for r in rows)) for i, c in enumerate(columns)]
    for row in (columns, *rows):
        print("  ".join(cell.ljust(w) if i < 2 else cell.rjust(w) for i, (cell, w) in enumerate(zip(row, widths))))
    def loss(t) -> str:  # LossTotals as saved: the mean, or why there is none.
        if t["status"] == "ok":
            return f"{t['mean']:.2f}"
        return {"infinite": "inf", "unsupported": "n/a", "no_targets": "-", "invalid": "invalid"}[t["status"]]

    def gain(g) -> str:  # GainTotals: finite-pair mean; '*' when some pairs were left out.
        if not g["pairs"] or g["unavailable"] == g["pairs"]:
            return "-" if not g["pairs"] else "n/a"
        if g["finite_mean"] is None:
            return "undef"
        return f"{g['finite_mean']:+.2f}" + ("*" if g["finite_pairs"] < g["pairs"] else "")

    print()
    print("probability metrics, nats per object (n/a: the model does not score probabilities; "
          "* = finite pairs only, see report.json)")
    columns = ("MODEL", "PHASE", "HIT@5", "MEAN ERR", "NLL", "ZERO-P", "JOINT NLL", "JOINT (2+)",
               "PRODUCT", "JOINT GAIN", "HIDDEN")
    rows = []
    for model, phases in [*report["models"].items(), *((f"[{n}]", v) for n, v in report["references"].items())]:
        for phase in ("prior", "posterior"):
            m = phases[phase]
            j, j2 = m["joint"], m["joint_multi"]
            rows.append((model, phase, num(m["hit5"]), num(m["error_mean"], pct=False), loss(m["nll"]),
                         str(m["nll"]["infinite"]), loss(j["joint"]), loss(j2["joint"]), loss(j["factorized"]),
                         gain(j["gain"]), f"{j['joint']['objects']} in {j['joint']['examples']}"))
    widths = [max(len(c), *(len(r[i]) for r in rows)) for i, c in enumerate(columns)]
    for row in (columns, *rows):
        print("  ".join(cell.ljust(w) if i < 2 else cell.rjust(w) for i, (cell, w) in enumerate(zip(row, widths))))

    print()
    print("observation-update gain: after minus before on the same hidden objects "
          "(negative search and cross-object evidence together)")
    columns = ("MODEL", "HIT@1", "HIT@3", "HIT@5", "NLL DROP", "JOINT NLL DROP", "PAIRED")
    rows = []
    for model, phases in [*report["models"].items(), *((f"[{n}]", v) for n, v in report["references"].items())]:
        u = phases["update"]
        signed = lambda v: "-" if v is None else f"{v * 100:+.0f} pts"
        rows.append((model, signed(u["hit1_delta"]), signed(u["hit3_delta"]), signed(u["hit5_delta"]),
                     gain(u["marginal_nll_reduction"]) if "marginal_nll_reduction" in u else "-",
                     gain(u["joint_nll_reduction"]) if "joint_nll_reduction" in u else "-",
                     f"{u['paired']} in {u['visits']} visits"))
    widths = [max(len(c), *(len(r[i]) for r in rows)) for i, c in enumerate(columns)]
    for row in (columns, *rows):
        print("  ".join(cell.ljust(w) if i < 1 else cell.rjust(w) for i, (cell, w) in enumerate(zip(row, widths))))
    e = report["expected"]
    print(f"[knows-mood] is the oracle (told the true mood); its expected Hit@1 over all objects is "
          f"{e['knows-mood']['hit1']:.0%}, Hit@3 {e['knows-mood']['hit3']:.0%}")
    print(f"wrote {out}/ (report.json, dataset.json, viewer.html, one folder per model)")
    return 0


def render_run(args: argparse.Namespace) -> int:
    """Re-render a saved experiment's viewer, e.g. an older run without the probability metrics."""
    from scene_bench.experiment import render_saved_run

    out = Path(args.out or f"outputs/{Path(args.run_dir).name}.html")
    render_saved_run(args.run_dir, out)
    print(f"wrote {out}")
    return 0


def add_trajectory_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--min-coverage", type=float, default=0.125,
                   help="gridworld: least fraction of cells a partial visit sees (default: 0.125, half a room)")
    p.add_argument("--sensor-radius", type=int, default=1,
                   help="gridworld: cells seen around the robot, within its room (default: 1)")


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

    p = commands.add_parser("benchmark", help="replay a household's days through a model and score it")
    p.add_argument("--dataset", choices=DATASETS, default="homer-plus")
    p.add_argument("--household", default="A", help="household letter, homer-plus only (default: A)")
    p.add_argument("--split", choices=("train", "test"), default="test", help="homer-plus only")
    p.add_argument("--config", default=DEFAULT_GRIDWORLD_CONFIG, help="gridworld spec (default: three_moods.json)")
    p.add_argument("--world-seed", type=int, default=0, help="seed for gridworld moods and placements (default: 0)")
    add_trajectory_options(p)
    p.add_argument("--model", choices=sorted(MODELS), default="last-seen")
    p.add_argument("--seed", type=int, default=0, help="seed for the visit plans (default: 0)")
    p.add_argument("--max-days", type=int, help="use only the first N days (gridworld: generate N, default 7)")
    p.add_argument("--move-threshold", type=float, default=0.1,
                   help="displacement in meters that counts as a move (default: 0.1)")
    p.add_argument("--output", metavar="DIR", help="write visit records, evaluation rows and summaries to DIR")
    p.set_defaults(func=benchmark)

    p = commands.add_parser("render-gridworld", help="draw a gridworld's moods and generated visits as HTML")
    p.add_argument("--config", default=DEFAULT_GRIDWORLD_CONFIG, help="gridworld spec (default: three_moods.json)")
    p.add_argument("--world-seed", type=int, default=0, help="seed for moods and placements (default: 0)")
    p.add_argument("--seed", type=int, default=0, help="seed for the visit plans (default: 0)")
    p.add_argument("--days", type=int, default=2, help="days to generate (default: 2)")
    p.add_argument("--full-visit-probability", type=float, default=0.2,
                   help="chance that a visit sees every cell (default: 0.2)")
    add_trajectory_options(p)
    p.add_argument("--models", nargs="+", choices=sorted(MODELS), default=list(MODELS),
                   help="models whose predictions to show (default: all)")
    p.add_argument("--hit-radius", type=float, default=1.0,
                   help="meters within which a top guess counts as correct (default: 1.0; 0.25 = exact cell)")
    p.add_argument("--move-threshold", type=float, default=0.1,
                   help="displacement in meters that counts as a move (default: 0.1)")
    p.add_argument("--out", default="outputs/gridworld.html", help="HTML file to write (default: outputs/gridworld.html)")
    p.set_defaults(func=render_gridworld)

    p = commands.add_parser("experiment", help="gridworld end to end: generate days, run baselines, report, render")
    p.add_argument("--config", default=DEFAULT_GRIDWORLD_CONFIG, help="gridworld spec (default: three_moods.json)")
    p.add_argument("--world-seed", type=int, default=0, help="seed for moods and placements (default: 0)")
    p.add_argument("--seed", type=int, default=0, help="seed for visit times and trajectories (default: 0)")
    p.add_argument("--days", type=int, default=7, help="days to generate (default: 7)")
    p.add_argument("--full-visit-probability", type=float, default=0.2,
                   help="chance that a visit sees every cell (default: 0.2)")
    add_trajectory_options(p)
    p.add_argument("--models", nargs="+", choices=sorted(MODELS), default=list(MODELS),
                   help="baselines to run (default: all)")
    p.add_argument("--hit-radius", type=float, default=1.0,
                   help="meters within which a top guess counts as correct (default: 1.0; 0.25 = exact cell)")
    p.add_argument("--move-threshold", type=float, default=0.1,
                   help="displacement in meters that counts as a move (default: 0.1)")
    p.add_argument("--out", help="output directory (default: runs/<config>-w<world seed>-s<seed>)")
    p.set_defaults(func=experiment)

    p = commands.add_parser("render-run", help="re-render a saved experiment directory's viewer")
    p.add_argument("run_dir", help="an experiment output directory, e.g. runs/one_mood-w0-s0")
    p.add_argument("--out", help="HTML file to write (default: outputs/<run dir name>.html)")
    p.set_defaults(func=render_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
