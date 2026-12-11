"""Run one model on one household's days and summarize the results."""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from random import Random

from .datasets.gridworld import DEFAULT_CONFIG as DEFAULT_GRIDWORLD_CONFIG
from .datasets.gridworld import GridworldSpec, generate_gridworld_day, load_gridworld_spec
from .datasets.homer import homer_day_paths, homer_room_ids, load_homer_day
from .evaluation.metrics import VisitSummary, summarize_visits
from .evaluation.records import EvaluationRow, ReplayDay, VisitRecord, to_json
from .evaluation.simulate import Simulation
from .models.base import ScenePredictionModel
from .models.histogram import BinnedHistogramModel, HistogramModel
from .models.last_seen import LastSeenModel
from .models.latent_map import GridworldAdapter, LatentMAPModel
from .protocol.sampler import generate_sessions, generate_visit_plan
from .protocol.trajectory import generate_trajectory_plan, generate_trajectory_sessions

DATASETS = ("homer-plus", "gridworld")
GRIDWORLD_DAYS = 7  # Days generated when max_days is not given.


def _gridworld_adapter(spec: GridworldSpec) -> GridworldAdapter:
    """One location per grid cell, for the spec's movable objects."""
    return GridworldAdapter(grid=spec.grid, object_ids=[o.id for o in spec.objects])


def _latent_map(spec: GridworldSpec | None) -> ScenePredictionModel:
    if spec is None:
        raise ValueError("Model 'latent-map' needs a gridworld spec; it does not support HOMER+ yet.")
    return LatentMAPModel(scene=_gridworld_adapter(spec))


def _histogram(spec: GridworldSpec | None) -> ScenePredictionModel:
    # Gridworld: counts over the same cells as latent-map, so their NLLs compare. HOMER+: spatial bins.
    return BinnedHistogramModel() if spec is None else HistogramModel(scene=_gridworld_adapter(spec))


# Each factory gets the gridworld spec, or None for datasets without one.
MODELS: dict[str, Callable[[GridworldSpec | None], ScenePredictionModel]] = {
    "last-seen": lambda spec: LastSeenModel(),
    "histogram": _histogram,
    "latent-map": _latent_map,
}


def make_model(name: str, spec: GridworldSpec | None = None) -> ScenePredictionModel:
    """A fresh instance of a registered model; gridworld-only models need ``spec``."""
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}. Choose from {', '.join(MODELS)}.")
    return MODELS[name](spec)


@dataclass(frozen=True)
class BenchmarkResult:
    days: tuple[ReplayDay, ...]
    visit_records: list[VisitRecord]
    evaluation_rows: list[EvaluationRow]
    summaries: list[VisitSummary]


def load_replay_days(
    *,
    dataset: str = "homer-plus",
    household: str = "A",
    split: str = "test",
    gridworld_config: str | Path = DEFAULT_GRIDWORLD_CONFIG,
    world_seed: int = 0,
    seed: int = 0,
    max_days: int | None = None,
    full_visit_probability: float = 0.2,
    min_coverage: float = 0.125,
    sensor_radius: int = 1,
) -> tuple[ReplayDay, ...]:
    """Load or generate days in order and sample their sessions.

    Depends only on the data and seeds, never the model. ``seed`` drives the
    visit plans. HOMER+ days come from disk (``household``, ``split``).
    Gridworld days are generated from ``gridworld_config`` and ``world_seed``:
    ``max_days`` of them (default GRIDWORLD_DAYS), with a mood and placement
    drawn at each planned visit; each day's ``metadata["moods"]`` lists them.
    Gridworld visits walk cell trajectories (see protocol.trajectory) that see
    all of the grid with probability ``full_visit_probability`` and otherwise
    a uniform fraction from ``min_coverage`` to 1; HOMER+ visits inspect rooms.
    """
    if dataset == "homer-plus":
        return _homer_days(household, split, Random(seed), max_days, full_visit_probability)
    if dataset == "gridworld":
        return _gridworld_days(
            load_gridworld_spec(gridworld_config), Random(seed), Random(world_seed),
            GRIDWORLD_DAYS if max_days is None else max_days,
            dict(full_visit_probability=full_visit_probability, min_coverage=min_coverage,
                 sensor_radius=sensor_radius),
        )
    raise ValueError(f"Unknown dataset {dataset!r}. Choose from {', '.join(DATASETS)}.")


def _visit_plan(room_ids, plan_seeds: Random, day_index: int, full_visit_probability: float):
    return generate_visit_plan(
        room_ids=room_ids,
        seed=plan_seeds.getrandbits(32),
        full_visit_probability=full_visit_probability,
        full_first_visit=day_index == 0,  # The replay's initialization visit.
    )


def _homer_days(household, split, plan_seeds, max_days, full_visit_probability) -> tuple[ReplayDay, ...]:
    paths = homer_day_paths(f"Household{household}", split)[:max_days]
    if not paths:
        raise ValueError(f"No days found for household {household!r}, split {split!r}.")
    days = []
    for day_index, path in enumerate(paths):
        timeline = load_homer_day(path)
        plan = _visit_plan(homer_room_ids(path), plan_seeds, day_index, full_visit_probability)
        days.append(ReplayDay(timeline.scene_id, day_index, timeline, generate_sessions(timeline, plan)))
    return tuple(days)


def _gridworld_days(spec, plan_seeds, world_seeds, num_days, plan_options) -> tuple[ReplayDay, ...]:
    if num_days < 1:
        raise ValueError("Generate at least one gridworld day.")
    days, previous_mood = [], None
    for day_index in range(num_days):
        # The plan comes first: the world is sampled at the planned visit times.
        plan = generate_trajectory_plan(
            spec, seed=plan_seeds.getrandbits(32), full_first_visit=day_index == 0, **plan_options
        )
        generated = generate_gridworld_day(
            spec,
            scene_id=f"gridworld/{spec.name}/{day_index:03d}",
            visit_times=[visit.time_minutes for visit in plan],
            seed=world_seeds.getrandbits(32),
            previous_mood=previous_mood,
        )
        previous_mood = generated.moods[-1]
        timeline = generated.timeline
        days.append(
            ReplayDay(
                timeline.scene_id, day_index, timeline, generate_trajectory_sessions(spec, timeline, plan),
                metadata={"moods": generated.moods, "coverage": tuple(visit.coverage for visit in plan)},
            )
        )
    return tuple(days)


def evaluate(
    model: str | ScenePredictionModel,
    days: Sequence[ReplayDay],
    *,
    move_threshold_m: float = 0.1,
    hit_radius_m: float = 1.0,
    scored_objects: Collection[str] | None = None,
    spec: GridworldSpec | None = None,
) -> BenchmarkResult:
    """Replay already-loaded days through a model and summarize.

    Give a registered name for a fresh instance, or a model object (e.g. an
    oracle that needs the world spec). With ``scored_objects``, only those
    objects' rows are kept and scored (e.g. a gridworld's movable objects), and
    only they form each visit's jointly scored hidden subset.
    ``spec`` is passed to a named model's factory (needed by gridworld-only models).
    """
    if isinstance(model, str):
        model = make_model(model, spec)
    visit_records, evaluation_rows = Simulation(model, days, scored_objects=scored_objects).run()
    if scored_objects is not None:
        keep = set(scored_objects)
        evaluation_rows = [row for row in evaluation_rows if row.object_id in keep]
    summaries = summarize_visits(
        visit_records, evaluation_rows, move_threshold_m=move_threshold_m, hit_radius_m=hit_radius_m
    )
    return BenchmarkResult(tuple(days), visit_records, evaluation_rows, summaries)


def run_benchmark(
    *,
    model: str = "last-seen",
    move_threshold_m: float = 0.1,
    hit_radius_m: float = 1.0,
    output_dir: str | Path | None = None,
    **day_options,
) -> BenchmarkResult:
    """Replay the days through a fresh model, summarize, and optionally save the raw output."""
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}. Choose from {', '.join(MODELS)}.")
    spec = None
    if day_options.get("dataset") == "gridworld":
        spec = load_gridworld_spec(day_options.get("gridworld_config", DEFAULT_GRIDWORLD_CONFIG))
    result = evaluate(
        model, load_replay_days(**day_options), move_threshold_m=move_threshold_m, hit_radius_m=hit_radius_m,
        spec=spec,
    )
    if output_dir is not None:
        save_result(result, output_dir)
    return result


def save_result(result: BenchmarkResult, output_dir: str | Path) -> None:
    """Write visit records, per-object rows, and summaries as JSON for later replay or plotting."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "visit_records.json": result.visit_records,
        "evaluation_rows.json": result.evaluation_rows,
        "summaries.json": result.summaries,
    }
    for name, value in outputs.items():
        (output_dir / name).write_text(json.dumps(_to_json(value), allow_nan=False) + "\n")


_to_json = to_json  # Infinite losses are saved as the string "inf", keeping the JSON valid.
