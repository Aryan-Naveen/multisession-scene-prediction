"""Per-visit metric summaries computed from simulation output.

Movement labels for both phases use the before context's last-seen positions
as the reference, so a posterior that has just seen an object move is still
scored against where the object was believed to be before the visit.

The prior is scored on every object in the snapshot. The posterior is scored
only on objects not observed this visit: for an observed object the model can
copy the observation, which makes a correct answer trivial.

Probability metrics exist only for models with ``joint_log_prob`` and are
pooled as totals (``LossTotals``, ``GainTotals``) that are summed across
visits before dividing. They are NLLs of the model's discrete location bins,
so two models compare only when their bins agree. A visit's *hidden* objects
are the scored objects it did not observe; their joint NLL is scored once per
visit and phase (``VisitRecord.joint_scores``), and compared with the product
of the same model's own marginals (``factorized``). ``ObservationGain`` pairs
the prior and posterior on exactly those hidden objects. It mixes what the
robot learns from searching empty cells with what seen objects say about the
unseen ones, and does not separate the two.
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from math import dist, inf
from statistics import fmean, median
from typing import Literal

from .records import XYZ, EvaluationRow, ScoreStatus, VisitRecord

Loss = tuple[ScoreStatus, "float | None"]  # A status and its finite NLL when "ok".


@dataclass(frozen=True)
class LossTotals:
    """-log p over examples, as sums: add these across visits, then read ``mean``.

    An example is one object (marginal NLL) or one visit's hidden subset (joint
    NLL); ``objects`` counts the objects inside the examples. ``mean`` is per
    object over the examples the model scored: inf if any had zero probability,
    None when nothing was scored or some output was invalid. ``status`` says which.
    """

    examples: int = 0
    objects: int = 0
    finite_examples: int = 0
    finite_objects: int = 0
    finite_sum: float = 0.0
    infinite: int = 0  # Zero-probability examples.
    unsupported: int = 0
    invalid: int = 0
    status: str = field(init=False)
    mean: float | None = field(init=False)

    def __post_init__(self) -> None:
        if self.examples == 0:
            status, mean = "no_targets", None
        elif self.unsupported == self.examples:
            status, mean = "unsupported", None
        elif self.invalid:
            status, mean = "invalid", None
        elif self.infinite:
            status, mean = "infinite", inf
        else:
            status, mean = "ok", self.finite_sum / self.finite_objects if self.finite_objects else 0.0
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "mean", mean)

    @property
    def supported(self) -> int:
        """Examples the model gave a score, finite or not."""
        return self.examples - self.unsupported

    @classmethod
    def of(cls, loss: Loss, objects: int = 1) -> "LossTotals":
        status, nll = loss
        if status == "no_targets" or objects == 0:
            return cls()
        if status == "ok":
            return cls(1, objects, 1, objects, nll)
        return cls(1, objects, infinite=status == "infinite", unsupported=status == "unsupported",
                   invalid=status == "invalid")

    def __add__(self, other: "LossTotals") -> "LossTotals":
        return LossTotals(*(getattr(self, k) + getattr(other, k) for k in _LOSS_SUMS))


_LOSS_SUMS = ("examples", "objects", "finite_examples", "finite_objects", "finite_sum", "infinite",
              "unsupported", "invalid")


@dataclass(frozen=True)
class GainTotals:
    """Paired NLL differences, reference minus candidate, in nats; sum, then read ``finite_mean``.

    Positive means the candidate scored the truth better. ``finite_mean`` is per
    object over the pairs where both losses are finite (None if there are none).
    The other pairs are counted, never averaged in: a candidate that alone gives
    zero probability is a negative infinite gain, the reverse a positive one,
    and both infinite (inf - inf) is undefined.
    """

    pairs: int = 0
    objects: int = 0
    finite_pairs: int = 0
    finite_objects: int = 0
    finite_sum: float = 0.0
    positive_infinite: int = 0
    negative_infinite: int = 0
    undefined: int = 0
    unavailable: int = 0  # Either side unsupported or invalid.
    finite_mean: float | None = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "finite_mean",
                           self.finite_sum / self.finite_objects if self.finite_objects else None)

    @classmethod
    def of(cls, reference: Loss, candidate: Loss, objects: int = 1) -> "GainTotals":
        (rs, rv), (cs, cv) = reference, candidate
        if objects == 0 or "no_targets" in (rs, cs):
            return cls()
        if {rs, cs} & {"unsupported", "invalid"}:
            return cls(1, objects, unavailable=1)
        if rs == cs == "ok":
            return cls(1, objects, 1, objects, rv - cv)
        return cls(1, objects, positive_infinite=cs == "ok", negative_infinite=rs == "ok",
                   undefined=rs == cs == "infinite")

    def __add__(self, other: "GainTotals") -> "GainTotals":
        return GainTotals(*(getattr(self, k) + getattr(other, k) for k in _GAIN_SUMS))


_GAIN_SUMS = ("pairs", "objects", "finite_pairs", "finite_objects", "finite_sum", "positive_infinite",
              "negative_infinite", "undefined", "unavailable")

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
    mean_nll: float | None  # nll.mean: inf on a zero-probability truth, None when unavailable.
    hit_at_k: dict[int, float | None]
    mean_xyz_error: float | None = None
    num_hits: dict[int, int] = field(default_factory=dict)
    nll: LossTotals = LossTotals()  # Marginal NLL, one example per object.


@dataclass(frozen=True)
class JointMetrics:
    """One visit's hidden scored objects scored together, in one phase.

    ``joint`` is the arrangement's NLL; ``factorized`` sums the same model's
    marginal NLLs on the same objects; ``gain`` is factorized minus joint.
    All are empty when nothing was hidden: that visit is not an example.
    """

    num_hidden: int
    joint: LossTotals
    factorized: LossTotals
    gain: GainTotals


@dataclass(frozen=True)
class PhaseSummary:
    movement: MovementMetrics
    all_objects: LocationMetrics
    movers: LocationMetrics
    joint: JointMetrics | None = None


@dataclass(frozen=True)
class Improvement:
    """Posterior minus prior Hit@K on actual movers not observed this visit."""

    num_compared: int
    hit_at_k_delta: dict[int, float | None]


@dataclass(frozen=True)
class ObservationGain:
    """Observation-update gain: posterior minus prior on exactly the same hidden objects.

    Paired over every scored object the visit did not observe, moved or not.
    It combines negative search evidence with cross-object inference and does
    not isolate either. NLL reductions are prior minus posterior (positive =
    the update helped); the joint one is one pair per visit, weighted by its
    hidden objects.
    """

    num_paired: int
    prior_hits: dict[int, int]
    posterior_hits: dict[int, int]
    hit_at_k_delta: dict[int, float | None]
    prior_nll: LossTotals
    posterior_nll: LossTotals
    marginal_nll_reduction: GainTotals
    joint_nll_reduction: GainTotals


@dataclass(frozen=True)
class VisitSummary:
    day_id: str
    visit_index: int
    prior: PhaseSummary
    posterior: PhaseSummary
    improvement: Improvement
    observation_gain: ObservationGain | None = None


def summarize_visits(
    visit_records: Sequence[VisitRecord],
    evaluation_rows: Iterable[EvaluationRow],
    *,
    move_threshold_m: float = 0.1,
    hit_radius_m: float = 1.0,
    ks: Sequence[int] = (1, 3, 5),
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
        joints = {ph: _joint(record, ph, phases) for ph in ("prior", "posterior")}
        summaries.append(
            VisitSummary(
                day_id=record.before.day_id,
                visit_index=visit_index,
                prior=_phase_summary(record, phases["prior"], movers, move_threshold_m, hit_radius_m, ks,
                                     joints["prior"]),
                posterior=_phase_summary(
                    record, unobserved_posterior, movers, move_threshold_m, hit_radius_m, ks,
                    joints["posterior"],
                ),
                improvement=_improvement(phases, movers, hit_radius_m, ks),
                observation_gain=_observation_gain(record, phases, hit_radius_m, ks),
            )
        )
    return summaries


def _row_loss(row: EvaluationRow) -> Loss:
    return row.location_nll_status, row.location_nll


def _sum_losses(losses: Sequence[Loss]) -> Loss:
    """The NLL of independent events: the sum, or the worst status among the parts."""
    if not losses:
        return "no_targets", None
    statuses = {status for status, _ in losses}
    for status in ("unsupported", "invalid", "infinite"):
        if status in statuses:
            return status, None
    return "ok", sum(nll for _, nll in losses)


def _hidden_ids(record: VisitRecord, phases: Mapping[str, list[EvaluationRow]]) -> tuple[str, ...]:
    """The hidden subset that was jointly scored, or, for an older record, the rows' unobserved objects."""
    for phase in ("prior", "posterior"):
        score = record.joint_scores.get(phase)
        if score is not None:
            return score.object_ids
    return tuple(sorted({row.object_id for row in phases["posterior"] if not row.observed_this_visit}))


def _joint_loss(record: VisitRecord, phase: str) -> Loss:
    score = record.joint_scores.get(phase)
    # A record saved before joint scoring existed: unavailable, not "nothing hidden".
    return ("unsupported", None) if score is None else (score.status, score.nll)


def _joint(record: VisitRecord, phase: str, phases: Mapping[str, list[EvaluationRow]]) -> JointMetrics:
    ids = _hidden_ids(record, phases)
    rows = {row.object_id: row for row in phases[phase]}
    # An object missing from the rows cannot be scored: the subset is never shrunk to fit.
    factorized = _sum_losses([_row_loss(rows[i]) if i in rows else ("unsupported", None) for i in ids])
    joint = _joint_loss(record, phase)
    n = len(ids)
    return JointMetrics(
        num_hidden=n,
        joint=LossTotals.of(joint, n),
        factorized=LossTotals.of(factorized, n),
        gain=GainTotals.of(factorized, joint, n),
    )


def _observation_gain(
    record: VisitRecord, phases: Mapping[str, list[EvaluationRow]], radius: float, ks: Sequence[int]
) -> ObservationGain:
    def hidden(rows: Iterable[EvaluationRow]) -> dict[str, EvaluationRow]:
        return {row.object_id: row for row in rows if not row.observed_this_visit}

    prior, posterior = hidden(phases["prior"]), hidden(phases["posterior"])
    shared = sorted(prior.keys() & posterior.keys())
    prior_hits = {k: sum(_hit(prior[i], k, radius) for i in shared) for k in ks}
    posterior_hits = {k: sum(_hit(posterior[i], k, radius) for i in shared) for k in ks}
    n = len(shared)
    return ObservationGain(
        num_paired=n,
        prior_hits=prior_hits,
        posterior_hits=posterior_hits,
        hit_at_k_delta={k: _ratio(posterior_hits[k] - prior_hits[k], n) for k in ks},
        prior_nll=sum((LossTotals.of(_row_loss(prior[i])) for i in shared), LossTotals()),
        posterior_nll=sum((LossTotals.of(_row_loss(posterior[i])) for i in shared), LossTotals()),
        marginal_nll_reduction=sum(
            (GainTotals.of(_row_loss(prior[i]), _row_loss(posterior[i])) for i in shared), GainTotals()
        ),
        joint_nll_reduction=GainTotals.of(
            _joint_loss(record, "prior"), _joint_loss(record, "posterior"), len(_hidden_ids(record, phases))
        ),
    )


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
    joint: JointMetrics | None = None,
) -> PhaseSummary:
    return PhaseSummary(
        movement=_movement(record, rows, movers, move_threshold_m),
        all_objects=_location(rows, hit_radius_m, ks),
        movers=_location([row for row in rows if row.object_id in movers], hit_radius_m, ks),
        joint=joint,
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
    covered = sum(1 for row in rows if row.predicted_locations)
    nll = sum((LossTotals.of(_row_loss(row)) for row in rows), LossTotals())
    return LocationMetrics(
        num_scored=len(rows),
        coverage=_ratio(covered, len(rows)),
        median_xyz_error=median(errors) if errors else None,
        mean_nll=nll.mean,
        hit_at_k={k: _hit_rate(rows, k, radius) for k in ks},
        mean_xyz_error=fmean(errors) if errors else None,
        num_hits={k: sum(_hit(row, k, radius) for row in rows) for k in ks},
        nll=nll,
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
    f1, tp, fp, fn, hit1, hit3, mover_hit1, error, n, movers; and hit5,
    error_mean, coverage, nll (marginal LossTotals per object), joint and
    joint_multi (visits with at least two hidden objects), each holding the
    joint and factorized LossTotals and their gain (GainTotals, factorized
    minus joint, nats per hidden object).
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
    scored = [r for r in rows if r.phase == phase and not (phase == "posterior" and r.observed_this_visit)]
    errors = [r.pred_xyz_error for r in scored if r.pred_xyz_error is not None]
    out["error"] = median(errors) if errors else None
    out["n"] = sum(ps.all_objects.num_scored for ps in phases)
    out["movers"] = sum(ps.movers.num_scored for ps in phases)
    # Added with the probability metrics; the keys above are unchanged.
    out["hit5"] = pooled_rate(lambda ps: ps.all_objects, 5)
    out["error_mean"] = fmean(errors) if errors else None
    out["coverage"] = _ratio(sum(bool(r.predicted_locations) for r in scored), len(scored))
    out["nll"] = asdict(sum((ps.all_objects.nll for ps in phases), LossTotals()))
    joints = [ps.joint for ps in phases if ps.joint is not None]
    multi = [j for j in joints if j.num_hidden >= 2]
    for key, js in (("joint", joints), ("joint_multi", multi)):
        out[key] = {
            "joint": asdict(sum((j.joint for j in js), LossTotals())),
            "factorized": asdict(sum((j.factorized for j in js), LossTotals())),
            "gain": asdict(sum((j.gain for j in js), GainTotals())),
        }
    return out


def pool_observation_gain(summaries: Sequence[VisitSummary], ks: Sequence[int] = (1, 3, 5)) -> dict:
    """Observation-update gain pooled over visits: summed hits and losses, then divided.

    Keys: paired (objects), visits (with any paired object), hit{k}_delta,
    prior_nll, posterior_nll (LossTotals), marginal_nll_reduction and
    joint_nll_reduction (GainTotals). Unavailable (None) for runs saved
    before these metrics existed.
    """
    gains = [s.observation_gain for s in summaries if s.observation_gain is not None]
    if not gains:
        return {"paired": 0, "visits": 0, **{f"hit{k}_delta": None for k in ks}}
    paired = sum(g.num_paired for g in gains)
    out = {"paired": paired, "visits": sum(g.num_paired > 0 for g in gains)}
    for k in ks:
        delta = sum(g.posterior_hits.get(k, 0) - g.prior_hits.get(k, 0) for g in gains)
        out[f"hit{k}_net"] = delta  # Posterior hits minus prior hits, for pooling windows.
        out[f"hit{k}_delta"] = _ratio(delta, paired)
    out["prior_nll"] = asdict(sum((g.prior_nll for g in gains), LossTotals()))
    out["posterior_nll"] = asdict(sum((g.posterior_nll for g in gains), LossTotals()))
    out["marginal_nll_reduction"] = asdict(sum((g.marginal_nll_reduction for g in gains), GainTotals()))
    out["joint_nll_reduction"] = asdict(sum((g.joint_nll_reduction for g in gains), GainTotals()))
    return out
