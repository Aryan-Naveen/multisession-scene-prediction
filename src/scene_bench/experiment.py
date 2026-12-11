"""A gridworld experiment end to end: generate the days, run every baseline, report, render.

``run_gridworld_experiment`` writes one directory:

    settings.json      the settings below, to rerun the experiment
    config.json        a copy of the gridworld spec used
    dataset.json       the generated days: snapshots, moods, sessions with trajectories
    report.json        pooled metrics per model, oracle and phase; closed-form ceiling; dataset stats
    <model>/           visit_records.json, evaluation_rows.json, summaries.json (the oracle too)
    viewer.html        the interactive player (see viz.gridworld)

Only movable objects are scored, in both the saved results and the viewer.
The oracle (models.oracles) is told the true mood, so it bounds what any
model can reach.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import fmean

from .benchmark import MODELS, _to_json, evaluate, load_replay_days, save_result
from .datasets.gridworld import DEFAULT_CONFIG, load_gridworld_spec
from .evaluation.metrics import pool_observation_gain, pool_visits
from .models.oracles import expected_hit_rates, reference_models
from .viz.gridworld import render_gridworld_html

PHASES = ("prior", "posterior")


@dataclass(frozen=True)
class GridworldExperiment:
    config: str = str(DEFAULT_CONFIG)
    world_seed: int = 0  # Moods and placements.
    seed: int = 0  # Visit times and trajectories.
    days: int = 7
    full_visit_probability: float = 0.2
    min_coverage: float = 0.125
    sensor_radius: int = 1
    models: tuple[str, ...] = field(default_factory=lambda: tuple(MODELS))
    hit_radius_m: float = 1.0
    move_threshold_m: float = 0.1


def _pooled(result) -> dict:
    """Each phase pooled, plus the matched prior-to-posterior observation-update gain."""
    return {**{ph: pool_visits(result.summaries, result.evaluation_rows, ph) for ph in PHASES},
            "update": pool_observation_gain(result.summaries)}


def run_gridworld_experiment(settings: GridworldExperiment, output_dir: str | Path) -> dict:
    """Run the experiment, write its directory, and return the report."""
    unknown = [m for m in settings.models if m not in MODELS]
    if unknown:
        raise ValueError(f"Unknown model(s) {unknown}. Choose from {', '.join(MODELS)}.")
    spec = load_gridworld_spec(settings.config)
    days = load_replay_days(
        dataset="gridworld",
        gridworld_config=settings.config,
        world_seed=settings.world_seed,
        seed=settings.seed,
        max_days=settings.days,
        full_visit_probability=settings.full_visit_probability,
        min_coverage=settings.min_coverage,
        sensor_radius=settings.sensor_radius,
    )
    movable = [o.id for o in spec.objects]
    results = {
        model: evaluate(model, days, move_threshold_m=settings.move_threshold_m,
                        hit_radius_m=settings.hit_radius_m, scored_objects=movable, spec=spec)
        for model in settings.models
    }
    references = {
        name: evaluate(model, days, move_threshold_m=settings.move_threshold_m,
                       hit_radius_m=settings.hit_radius_m, scored_objects=movable)
        for name, model in reference_models(spec, days, settings.hit_radius_m).items()
    }

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_text(json.dumps(asdict(settings), indent=2) + "\n")
    (out / "config.json").write_text(Path(settings.config).read_text())
    (out / "dataset.json").write_text(json.dumps(_to_json(days)) + "\n")
    for model, result in {**results, **references}.items():
        save_result(result, out / model)

    moods = [m for day in days for m in day.metadata["moods"]]
    coverage = [c for day in days for c in day.metadata["coverage"]]
    report = {
        "settings": asdict(settings),
        "dataset": {
            "name": spec.name,
            "days": len(days),
            "visits": len(moods),
            "mood_counts": dict(sorted(Counter(moods).items())),
            "mean_coverage": fmean(coverage),
            "full_coverage_visits": sum(c >= 1.0 for c in coverage),
            "mood_persistence": spec.mood_persistence,
        },
        "expected": expected_hit_rates(spec, settings.hit_radius_m),
        "models": {model: _pooled(r) for model, r in results.items()},
        "references": {name: _pooled(r) for name, r in references.items()},
    }
    (out / "report.json").write_text(json.dumps(_to_json(report), indent=2, allow_nan=False) + "\n")
    (out / "viewer.html").write_text(render_gridworld_html(
        spec, days, {m: (r.visit_records, r.evaluation_rows) for m, r in results.items()},
        references={n: (r.visit_records, r.evaluation_rows) for n, r in references.items()},
        hit_radius_m=settings.hit_radius_m, move_threshold_m=settings.move_threshold_m,
    ))
    return report


def load_saved_run(run_dir: str | Path) -> tuple:
    """Read an experiment directory back: (spec, days, results, references, settings).

    ``results`` and ``references`` map a name to (visit records, evaluation
    rows), as ``render_gridworld_html`` takes them. Runs saved before the
    probability metrics load too: their rows read as unsupported and their
    records carry no joint scores, so those metrics show as unavailable.
    """
    from .datasets.gridworld import load_gridworld_spec
    from .datasets.timeline import Object, SceneTimeline, Snapshot
    from .evaluation.records import (EvaluationRow, JointScore, LastSeen, LocationCandidate, ReplayDay,
                                     VisitContext, VisitRecord)
    from .models.oracles import REFERENCE_LABELS
    from .protocol.sessions import Session

    run = Path(run_dir)
    settings = json.loads((run / "settings.json").read_text())
    spec = load_gridworld_spec(run / "config.json")

    def obj(d):
        return Object(d["id"], d["label"], tuple(d["position_xyz"]), d.get("room_id"))

    def session(d):
        return Session(d["time_minutes"], tuple(d["inspected_room_ids"]), tuple(map(obj, d["observed_objects"])),
                       tuple(map(tuple, d.get("trajectory", ()))), tuple(map(tuple, d.get("visible_cells", ()))))

    def context(d):
        seen = {k: LastSeen(obj(v["object"]), v["observed_at_minutes"], v["observed_visit_index"])
                for k, v in d["last_seen"].items()}
        return VisitContext(d["day_id"], d["visit_index"], d["time_of_day_minutes"], d["time_minutes"], seen)

    def record(d):
        joint = {ph: JointScore(tuple(j["object_ids"]), j["status"], j.get("nll"), j.get("detail", ""))
                 for ph, j in d.get("joint_scores", {}).items()}
        return VisitRecord(context(d["before"]), session(d["observation"]), context(d["after"]), joint)

    def row(d):
        cands = tuple(LocationCandidate(tuple(c["xyz"]), c["confidence"]) for c in d["predicted_locations"])
        return EvaluationRow(d["day_id"], d["visit_index"], d["phase"], d["object_id"], tuple(d["true_xyz"]), cands,
                             d["observed_this_visit"], d["pred_xyz_error"], d.get("location_nll"),
                             d.get("location_nll_status", "unsupported"))

    days = tuple(
        ReplayDay(
            d["day_id"], d["day_index"],
            SceneTimeline(d["timeline"]["scene_id"], {k: obj(v) for k, v in d["timeline"]["objects"].items()},
                          tuple(Snapshot(s["time_minutes"], tuple(map(obj, s["objects"])))
                                for s in d["timeline"]["snapshots"])),
            tuple(map(session, d["sessions"])), d.get("metadata", {}),
        )
        for d in json.loads((run / "dataset.json").read_text())
    )

    def outputs(name):
        return ([record(d) for d in json.loads((run / name / "visit_records.json").read_text())],
                [row(d) for d in json.loads((run / name / "evaluation_rows.json").read_text())])

    results = {m: outputs(m) for m in settings["models"] if (run / m).is_dir()}
    references = {n: outputs(n) for n in REFERENCE_LABELS if (run / n).is_dir()}
    return spec, days, results, references, settings


def render_saved_run(run_dir: str | Path, out: str | Path) -> None:
    """Re-render a saved experiment's viewer with the current viewer code."""
    spec, days, results, references, settings = load_saved_run(run_dir)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(render_gridworld_html(
        spec, days, results, references=references, hit_radius_m=settings["hit_radius_m"],
        move_threshold_m=settings["move_threshold_m"],
    ))
