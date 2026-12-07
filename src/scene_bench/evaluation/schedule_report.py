"""Evaluator-side diagnostics for a curated schedule, written as ``schedule.json``.

Ground truth lives here, never in the sessions a model sees: the away-from-home
counts, which away objects each visit exposed or left hidden, and the visit's
diagnostic group. "Away" compares an object's placement with its placement at
the config's home time that day; it is separate from the movement metrics in
``metrics.py``, which compare against where the object was last seen.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import asdict, is_dataclass

from ..protocol.sampler import BUCKETS, CuratedPlan, CuratedScheduleConfig, gap_distribution
from .records import ReplayDay, VisitRecord

GROUPS = ("settled", "all_seen", "mixed", "all_missed")
GROUP_LABELS = {
    "settled": "No focus object away",
    "all_seen": "Every away object seen",
    "mixed": "One away object seen, another hidden",
    "all_missed": "Every away object hidden",
}


def visit_group(away_seen: int, away_hidden: int) -> str:
    if away_seen + away_hidden == 0:
        return "settled"
    if away_hidden == 0:
        return "all_seen"
    return "mixed" if away_seen else "all_missed"


def _clock(minutes: float) -> str:
    total = int(round(minutes))
    return f"{total // 60:02d}:{total % 60:02d}"


def _placement_json(value: Hashable | None):
    if value is None:
        return None
    return asdict(value) if is_dataclass(value) else str(value)


def schedule_report(
    config: CuratedScheduleConfig,
    plan: CuratedPlan,
    days: Sequence[ReplayDay],
    visit_records: Sequence[VisitRecord],
    placement_at: Sequence[Callable[[float], Mapping[str, Hashable]]] | None = None,
) -> dict:
    """The realized plan, per-visit diagnostics and the quota/gap summary, as plain JSON data."""
    if len(plan.visits) != len(visit_records):
        raise ValueError(f"{len(plan.visits)} planned visits but {len(visit_records)} visit records")

    visits = []
    for index, (planned, record) in enumerate(zip(plan.visits, visit_records)):
        if record.before.time_of_day_minutes != planned.time_minutes or record.before.day_id != days[planned.day_index].day_id:
            raise ValueError(f"Visit {index} does not match the plan")
        observed = {obj.id for obj in record.observation.observed_objects}
        entry = {
            "visit_index": index,
            "day_id": record.before.day_id,
            "day_index": planned.day_index,
            "arrival_minutes": planned.time_minutes,
            "arrival": _clock(planned.time_minutes),
            "initialization": planned.initialization,
            "route": planned.route,
            "patch_ids": list(planned.patch_ids),
            "focus_observed": sorted(o for o in config.focus_objects if o in observed),
        }
        if not planned.initialization:
            seen = sorted(o for o in planned.away_ids if o in observed)
            hidden = sorted(o for o in planned.away_ids if o not in observed)
            away_objects = []
            for object_id in planned.away_ids:
                item = {"id": object_id, "name": config.focus_objects[object_id], "observed": object_id in observed}
                if placement_at is not None:
                    lookup = placement_at[planned.day_index]
                    item["home"] = _placement_json(lookup(config.home_time).get(object_id))
                    item["now"] = _placement_json(lookup(planned.time_minutes).get(object_id))
                away_objects.append(item)
            entry.update(
                away_count=len(planned.away_ids),
                bucket=planned.bucket,
                away_objects=away_objects,
                away_seen=seen,
                away_hidden=hidden,
                exposed_one_while_another_hidden=bool(seen) and bool(hidden),
                group=visit_group(len(seen), len(hidden)),
            )
        visits.append(entry)

    scored = [v for v in visits if not v["initialization"]]
    return {
        "schema": "scene-bench/curated-schedule/1",
        "config": config.raw,
        "summary": {
            "target_scored_visits": config.target_scored_visits,
            "scored_visits": len(scored),
            "shortfall": max(config.target_scored_visits - len(scored), 0),
            "bucket_targets": dict(config.bucket_targets),
            "bucket_achieved": dict(plan.achieved),
            "bucket_shortfall": dict(plan.shortfall),
            "eligible_candidates": dict(plan.candidate_counts),
            "gaps": gap_distribution(plan.gaps_minutes, config.min_gap_minutes, config.preferred_gap_minutes),
            "groups": {g: sum(1 for v in scored if v["group"] == g) for g in GROUPS},
            "group_labels": GROUP_LABELS,
            "exposed_one_while_another_hidden": sum(v["exposed_one_while_another_hidden"] for v in scored),
            "buckets": list(BUCKETS),
        },
        "visits": visits,
    }
