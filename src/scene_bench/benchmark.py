"""Run one model on one household's days and summarize the results."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from random import Random

from .datasets.homer import homer_day_paths, homer_room_ids, load_homer_day
from .evaluation.metrics import VisitSummary, summarize_visits
from .evaluation.records import EvaluationRow, ReplayDay, VisitRecord
from .evaluation.simulate import Simulation
from .models.base import ScenePredictionModel
from .models.histogram import HistogramModel
from .models.last_seen import LastSeenModel
from .protocol.sampler import generate_sessions, generate_visit_plan

DATASETS = ("homer-plus",)
MODELS: dict[str, Callable[[], ScenePredictionModel]] = {
    "last-seen": LastSeenModel,
    "histogram": HistogramModel,
}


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
    seed: int = 0,
    max_days: int | None = None,
    full_visit_probability: float = 0.2,
) -> tuple[ReplayDay, ...]:
    """Load days in order and sample their sessions. Depends only on the data and seed, never the model."""
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset!r}. Choose from {', '.join(DATASETS)}.")
    paths = homer_day_paths(f"Household{household}", split)[:max_days]
    if not paths:
        raise ValueError(f"No days found for household {household!r}, split {split!r}.")

    day_seeds = Random(seed)
    days = []
    for day_index, path in enumerate(paths):
        timeline = load_homer_day(path)
        plan = generate_visit_plan(
            room_ids=homer_room_ids(path),
            seed=day_seeds.getrandbits(32),
            full_visit_probability=full_visit_probability,
            full_first_visit=day_index == 0,  # The replay's initialization visit.
        )
        days.append(
            ReplayDay(
                day_id=timeline.scene_id,
                day_index=day_index,
                timeline=timeline,
                sessions=generate_sessions(timeline, plan),
            )
        )
    return tuple(days)


def run_benchmark(
    *,
    model: str = "last-seen",
    move_threshold_m: float = 0.1,
    output_dir: str | Path | None = None,
    **day_options,
) -> BenchmarkResult:
    """Replay the days through a fresh model, summarize, and optionally save the raw output."""
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}. Choose from {', '.join(MODELS)}.")
    days = load_replay_days(**day_options)
    visit_records, evaluation_rows = Simulation(MODELS[model](), days).run()
    summaries = summarize_visits(visit_records, evaluation_rows, move_threshold_m=move_threshold_m)
    result = BenchmarkResult(days, visit_records, evaluation_rows, summaries)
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
        (output_dir / name).write_text(json.dumps(_to_json(value)) + "\n")


def _to_json(value):
    if is_dataclass(value):
        return {f.name: _to_json(getattr(value, f.name)) for f in fields(value) if not f.name.startswith("_")}
    if isinstance(value, Mapping):
        return {str(k): _to_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json(v) for v in value]
    return value
