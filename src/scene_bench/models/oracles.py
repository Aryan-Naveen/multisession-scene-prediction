"""Reference models that read the gridworld's generative model: ceilings for the baselines.

Each predicts, per object, the cells that catch the most probability within
the hit radius (greedily, for its top 3 guesses) under some distribution:

- ``KnowsMoodOracle``: the true mood's. No model can beat it on average.
- ``InfersMoodOracle``: the mood posterior given the objects seen *this visit*
  (Bayes over the moods, prior = mood weights). Before a visit it has seen
  nothing and equals the mood-blind oracle. It ignores history, which is
  exact when ``mood_persistence`` is 0; with persistence, a model that
  tracks the mood across visits can beat it.
- ``MoodBlindOracle``: the moods averaged by weight. This is the best any
  model can do without inferring the mood; the histogram converges to it.

``expected_hit_rates`` gives the first and last ceilings in closed form.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from ..datasets.gridworld import GridworldSpec
from ..evaluation.records import LocationCandidate, ReplayDay, VisitContext
from ..protocol.sessions import Session

TOP_K = 3


class _CellPicker:
    """Greedy best guesses over a distribution on cells, for one hit radius."""

    def __init__(self, spec: GridworldSpec, hit_radius_m: float) -> None:
        self.spec = spec
        self.cells = spec.grid.cells()
        self.index = {c: i for i, c in enumerate(self.cells)}
        cm = spec.grid.cell_m
        self.near = [[j for j, d in enumerate(self.cells) if math.dist(c, d) * cm <= hit_radius_m + 1e-9]
                     for c in self.cells]
        self.xyz = [spec.grid.xyz((c + 0.5, r + 0.5)) for c, r in self.cells]

    def pick(self, p: Sequence[float], k: int = TOP_K) -> list[tuple[int, float]]:
        """Up to k cells, each adding the most not-yet-covered mass; with that mass."""
        covered: set[int] = set()
        picks = []
        for _ in range(k):
            gains = [sum(p[j] for j in near if j not in covered) for near in self.near]
            best = max(range(len(gains)), key=gains.__getitem__)
            picks.append((best, gains[best]))
            covered.update(self.near[best])
        return picks

    def candidates(self, p: Sequence[float]) -> tuple[LocationCandidate, ...]:
        return tuple(LocationCandidate(xyz=self.xyz[i], confidence=mass) for i, mass in self.pick(p))


def _mix(spec: GridworldSpec, object_id: str, weights: Mapping[str, float]) -> list[float]:
    total = sum(weights.values())
    per = [(w / total, spec.cell_probabilities(m, object_id)) for m, w in weights.items() if w > 0]
    return [sum(w * p[i] for w, p in per) for i in range(len(spec.grid.cells()))]


def _prior(spec: GridworldSpec) -> dict[str, float]:
    return {m.id: m.weight for m in spec.moods}


class MoodBlindOracle:
    def __init__(self, spec: GridworldSpec, hit_radius_m: float) -> None:
        picker = _CellPicker(spec, hit_radius_m)
        self._predictions = {o.id: picker.candidates(_mix(spec, o.id, _prior(spec))) for o in spec.objects}

    def observe(self, session: Session) -> None:
        pass

    def predict(self, context: VisitContext) -> Mapping[str, tuple[LocationCandidate, ...]]:
        return self._predictions


class KnowsMoodOracle:
    """Reads each visit's true mood from the replay days' metadata."""

    def __init__(self, spec: GridworldSpec, days: Sequence[ReplayDay], hit_radius_m: float) -> None:
        picker = _CellPicker(spec, hit_radius_m)
        self._mood = {
            (day.day_id, session.time_minutes): mood
            for day in days for session, mood in zip(day.sessions, day.metadata["moods"])
        }
        self._predictions = {
            m.id: {o.id: picker.candidates(spec.cell_probabilities(m.id, o.id)) for o in spec.objects}
            for m in spec.moods
        }

    def observe(self, session: Session) -> None:
        pass

    def predict(self, context: VisitContext) -> Mapping[str, tuple[LocationCandidate, ...]]:
        return self._predictions[self._mood[context.day_id, context.time_of_day_minutes]]


class InfersMoodOracle:
    """Stateless: the objects seen this visit are the last-seen entries stamped with the visit's clock."""

    def __init__(self, spec: GridworldSpec, hit_radius_m: float) -> None:
        self.spec = spec
        self._picker = _CellPicker(spec, hit_radius_m)
        self._movable = {o.id for o in spec.objects}
        self._blind = MoodBlindOracle(spec, hit_radius_m)

    def observe(self, session: Session) -> None:
        pass

    def posterior(self, context: VisitContext) -> dict[str, float] | None:
        """P(mood | objects seen this visit), or None when nothing was seen yet."""
        seen = [ls.object for oid, ls in context.last_seen.items()
                if oid in self._movable and ls.observed_at_minutes == context.time_minutes]
        if not seen:
            return None
        log_post = {}
        for mood in self.spec.moods:
            total = math.log(mood.weight)
            for obj in seen:
                x, _, z = obj.position_xyz
                cell = (int(x / self.spec.grid.cell_m), int(z / self.spec.grid.cell_m))
                p = self.spec.cell_probabilities(mood.id, obj.id)[self._picker.index[cell]]
                total += math.log(max(p, 1e-300))
            log_post[mood.id] = total
        top = max(log_post.values())
        return {m: math.exp(v - top) for m, v in log_post.items()}

    def predict(self, context: VisitContext) -> Mapping[str, tuple[LocationCandidate, ...]]:
        weights = self.posterior(context)
        if weights is None:
            return self._blind.predict(context)
        return {o.id: self._picker.candidates(_mix(self.spec, o.id, weights)) for o in self.spec.objects}


REFERENCE_LABELS = {
    "knows-mood": "oracle: knows the mood",
    "infers-mood": "oracle: infers mood from the visit",
    "mood-blind": "oracle: best mood-blind guess",
}


def reference_models(spec: GridworldSpec, days: Sequence[ReplayDay], hit_radius_m: float) -> dict:
    """Fresh reference models, keyed as in REFERENCE_LABELS."""
    return {
        "knows-mood": KnowsMoodOracle(spec, days, hit_radius_m),
        "infers-mood": InfersMoodOracle(spec, hit_radius_m),
        "mood-blind": MoodBlindOracle(spec, hit_radius_m),
    }


def expected_hit_rates(spec: GridworldSpec, hit_radius_m: float) -> dict[str, dict[str, float]]:
    """Closed-form Hit@1 and Hit@3 over all movable objects, for knows-mood and mood-blind."""
    picker = _CellPicker(spec, hit_radius_m)
    prior = _prior(spec)
    total = sum(prior.values())
    out = {"knows-mood": {"hit1": 0.0, "hit3": 0.0}, "mood-blind": {"hit1": 0.0, "hit3": 0.0}}
    n = len(spec.objects)
    for obj in spec.objects:
        for mood in spec.moods:
            masses = [mass for _, mass in picker.pick(spec.cell_probabilities(mood.id, obj.id))]
            out["knows-mood"]["hit1"] += mood.weight / total * masses[0] / n
            out["knows-mood"]["hit3"] += mood.weight / total * sum(masses) / n
        masses = [mass for _, mass in picker.pick(_mix(spec, obj.id, prior))]
        out["mood-blind"]["hit1"] += masses[0] / n
        out["mood-blind"]["hit3"] += sum(masses) / n
    return out
