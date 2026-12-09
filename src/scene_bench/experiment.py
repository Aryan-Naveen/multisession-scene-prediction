"""A gridworld experiment end to end: generate the days, run every baseline, report, render.

``run_gridworld_experiment`` writes one directory:

    settings.json      the settings below, to rerun the experiment
    config.json        a copy of the gridworld spec used
    dataset.json       the generated days: snapshots, moods, sessions with trajectories
    report.json        pooled metrics per model, oracle and phase; closed-form ceilings; dataset stats
    <model>/           visit_records.json, evaluation_rows.json, summaries.json (oracles too)
    viewer.html        the interactive player (see viz.gridworld)

Only movable objects are scored, in both the saved results and the viewer.
The oracles (models.oracles) read the generative model, so they bound what
the baselines, or any model with or without mood inference, can reach.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import fmean

from .benchmark import MODELS, _to_json, evaluate, load_replay_days, save_result
from .datasets.gridworld import DEFAULT_CONFIG, load_gridworld_spec
from .evaluation.metrics import pool_visits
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
                        hit_radius_m=settings.hit_radius_m, scored_objects=movable)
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
        "models": {
            model: {ph: pool_visits(r.summaries, r.evaluation_rows, ph) for ph in PHASES}
            for model, r in results.items()
        },
        "references": {
            name: {ph: pool_visits(r.summaries, r.evaluation_rows, ph) for ph in PHASES}
            for name, r in references.items()
        },
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "viewer.html").write_text(render_gridworld_html(
        spec, days, {m: (r.visit_records, r.evaluation_rows) for m, r in results.items()},
        references={n: (r.visit_records, r.evaluation_rows) for n, r in references.items()},
        hit_radius_m=settings.hit_radius_m, move_threshold_m=settings.move_threshold_m,
    ))
    return report
