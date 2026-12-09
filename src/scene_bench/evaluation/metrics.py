"""Per-visit metric summaries computed from simulation output.

Movement labels for both phases use the before context's last-seen positions
as the reference, so a posterior that has just seen an object move is still
scored against where the object was believed to be before the visit.

The prior is scored on every object in the snapshot. The posterior is scored
only on objects not observed this visit: for an observed object the model can
copy the observation, which makes a correct answer trivial.
"""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import dist
from statistics import fmean, median
from typing import Literal

from .records import XYZ, EvaluationRow, VisitRecord

Phase = Literal["prior", "posterior"]


@dataclass(frozen=True)
class MovementCounts:
    """Confusion counts for move detection. Pool these across visits before scoring."""

    tp: int = 0
    fp: int = 0
    fn: int = 0

    def __add__(self, other: "MovementCounts") -> "MovementCounts":
        return MovementCounts(self.tp + other.tp, self.fp + other.fp, self.fn + other.fn)

    @property
    def precision(self) -> float | None:
        return _ratio(self.tp, self.tp + self.fp)

    @property
    def recall(self) -> float | None:
        return _ratio(self.tp, self.tp + self.fn)

    @property
    def f1(self) -> float | None:
        return _ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn)


@dataclass(frozen=True)
class MovementMetrics:
    counts: MovementCounts
    precision: float | None
    recall: float | None
    f1: float | None


@dataclass(frozen=True)
class LocationMetrics:
    num_scored: int
    coverage: float | None  # Fraction of scored objects with at least one candidate.
    median_xyz_error: float | None
    mean_nll: float | None
    hit_at_k: dict[int, float | None]


@dataclass(frozen=True)
class PhaseSummary:
    movement: MovementMetrics
    all_objects: LocationMetrics
    movers: LocationMetrics


@dataclass(frozen=True)
class Improvement:
    """Posterior minus prior Hit@K on actual movers not observed this visit."""

    num_compared: int
    hit_at_k_delta: dict[int, float | None]


@dataclass(frozen=True)
class VisitSummary:
    day_id: str
    visit_index: int
    prior: PhaseSummary
    posterior: PhaseSummary
    improvement: Improvement


def summarize_visits(
    visit_records: Sequence[VisitRecord],
    evaluation_rows: Iterable[EvaluationRow],
    *,
    move_threshold_m: float = 0.1,
    hit_radius_m: float = 1.0,
    ks: Sequence[int] = (1, 3),
) -> list[VisitSummary]:
    """Summarize each scored visit, in visit order. Unscored visits are skipped."""
    if move_threshold_m < 0 or hit_radius_m < 0:
        raise ValueError("Thresholds must be nonnegative.")
    if not ks or any(k < 1 for k in ks):
        raise ValueError("Supply at least one K, each at least 1.")

    records = {record.before.visit_index: record for record in visit_records}
    grouped: dict[int, dict[str, list[EvaluationRow]]] = defaultdict(
        lambda: {"prior": [], "posterior": []}
    )
    for row in evaluation_rows:
        if row.visit_index not in records:
            raise ValueError(f"No visit record for evaluation row at visit {row.visit_index}.")
        grouped[row.visit_index][row.phase].append(row)

    summaries = []
    for visit_index in sorted(grouped):
        record = records[visit_index]
        phases = grouped[visit_index]
        movers = _actual_movers(record, phases["prior"] + phases["posterior"], move_threshold_m)
        unobserved_posterior = [row for row in phases["posterior"] if not row.observed_this_visit]
        summaries.append(
            VisitSummary(
                day_id=record.before.day_id,
                visit_index=visit_index,
                prior=_phase_summary(record, phases["prior"], movers, move_threshold_m, hit_radius_m, ks),
                posterior=_phase_summary(
                    record, unobserved_posterior, movers, move_threshold_m, hit_radius_m, ks
                ),
                improvement=_improvement(phases, movers, hit_radius_m, ks),
            )
        )
    return summaries


def _actual_movers(
    record: VisitRecord, rows: Iterable[EvaluationRow], threshold: float
) -> frozenset[str]:
    """Objects whose true position is farther than threshold from the before last-seen."""
    movers = set()
    for row in rows:
        reference = _reference_xyz(record, row.object_id)
        if reference is not None and dist(reference, row.true_xyz) > threshold:
            movers.add(row.object_id)
    return frozenset(movers)


def _reference_xyz(record: VisitRecord, object_id: str) -> XYZ | None:
    last_seen = record.before.last_seen.get(object_id)
    return None if last_seen is None else last_seen.object.position_xyz


def _phase_summary(
    record: VisitRecord,
    rows: Sequence[EvaluationRow],
    movers: frozenset[str],
    move_threshold_m: float,
    hit_radius_m: float,
    ks: Sequence[int],
) -> PhaseSummary:
    return PhaseSummary(
        movement=_movement(record, rows, movers, move_threshold_m),
        all_objects=_location(rows, hit_radius_m, ks),
        movers=_location([row for row in rows if row.object_id in movers], hit_radius_m, ks),
    )


def _movement(
    record: VisitRecord,
    rows: Iterable[EvaluationRow],
    movers: frozenset[str],
    threshold: float,
) -> MovementMetrics:
    tp = fp = fn = 0
    for row in rows:
        reference = _reference_xyz(record, row.object_id)
        if reference is None:
            continue
        # No candidates means no predicted move, so a mover becomes a false negative.
        predicted_move = bool(row.predicted_locations) and (
            dist(reference, row.predicted_locations[0].xyz) > threshold
        )
        actual_move = row.object_id in movers
        tp += predicted_move and actual_move
        fp += predicted_move and not actual_move
        fn += actual_move and not predicted_move
    counts = MovementCounts(tp, fp, fn)
    return MovementMetrics(counts, counts.precision, counts.recall, counts.f1)


def _location(rows: Sequence[EvaluationRow], radius: float, ks: Sequence[int]) -> LocationMetrics:
    errors = [row.pred_xyz_error for row in rows if row.pred_xyz_error is not None]
    nlls = [row.location_nll for row in rows if row.location_nll is not None]
    covered = sum(1 for row in rows if row.predicted_locations)
    return LocationMetrics(
        num_scored=len(rows),
        coverage=_ratio(covered, len(rows)),
        median_xyz_error=median(errors) if errors else None,
        mean_nll=fmean(nlls) if nlls else None,
        hit_at_k={k: _hit_rate(rows, k, radius) for k in ks},
    )


def _hit(row: EvaluationRow, k: int, radius: float) -> bool:
    return any(dist(c.xyz, row.true_xyz) <= radius for c in row.predicted_locations[:k])


def _hit_rate(rows: Sequence[EvaluationRow], k: int, radius: float) -> float | None:
    return _ratio(sum(_hit(row, k, radius) for row in rows), len(rows))


def _improvement(
    phases: dict[str, list[EvaluationRow]],
    movers: frozenset[str],
    radius: float,
    ks: Sequence[int],
) -> Improvement:
    def eligible(rows: Iterable[EvaluationRow]) -> dict[str, EvaluationRow]:
        return {
            row.object_id: row
            for row in rows
            if row.object_id in movers and not row.observed_this_visit
        }

    prior, posterior = eligible(phases["prior"]), eligible(phases["posterior"])
    shared = sorted(prior.keys() & posterior.keys())
    deltas: dict[int, float | None] = {}
    for k in ks:
        before = _hit_rate([prior[i] for i in shared], k, radius)
        after = _hit_rate([posterior[i] for i in shared], k, radius)
        deltas[k] = None if before is None or after is None else after - before
    return Improvement(num_compared=len(shared), hit_at_k_delta=deltas)


def _ratio(numerator: float, denominator: float) -> float | None:
    return None if denominator == 0 else numerator / denominator


def pool_visits(summaries: Sequence[VisitSummary], rows: Sequence[EvaluationRow], phase: str) -> dict:
    """One phase's metrics pooled over every scored visit, as a flat dict.

    Movement counts are summed before scoring and Hit@K rates are weighted by
    the objects each visit scored, so busy visits count more than quiet ones.
    The median error is taken over the pooled rows. Keys: precision, recall,
    f1, tp, fp, fn, hit1, hit3, mover_hit1, error, n, movers.
    """
    phases = [getattr(s, phase) for s in summaries]
    counts = sum((ps.movement.counts for ps in phases), MovementCounts())

    def pooled_rate(get, k: int) -> float | None:
        pairs = [(get(ps).hit_at_k.get(k), get(ps).num_scored) for ps in phases]
        pairs = [(rate, n) for rate, n in pairs if rate is not None]
        total = sum(n for _, n in pairs)
        return None if total == 0 else sum(rate * n for rate, n in pairs) / total

    out = {"precision": counts.precision, "recall": counts.recall, "f1": counts.f1,
           "tp": counts.tp, "fp": counts.fp, "fn": counts.fn,
           "hit1": pooled_rate(lambda ps: ps.all_objects, 1), "hit3": pooled_rate(lambda ps: ps.all_objects, 3),
           "mover_hit1": pooled_rate(lambda ps: ps.movers, 1)}
    errors = [r.pred_xyz_error for r in rows if r.phase == phase and r.pred_xyz_error is not None
              and not (phase == "posterior" and r.observed_this_visit)]
    out["error"] = median(errors) if errors else None
    out["n"] = sum(ps.all_objects.num_scored for ps in phases)
    out["movers"] = sum(ps.movers.num_scored for ps in phases)
    return out
