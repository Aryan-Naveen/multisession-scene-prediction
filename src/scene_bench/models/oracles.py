"""The reference oracle: a ceiling read from the gridworld's generative model.

``KnowsMoodOracle`` is told each visit's true mood and predicts, per object,
the cells that catch the most of that mood's probability within the hit
radius (greedily, for its top 3 guesses). No model can beat it on average.
``expected_hit_rates`` gives its Hit@1 and Hit@3 in closed form.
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
        cells = spec.grid.cells()
        cm = spec.grid.cell_m
        self.near = [[j for j, d in enumerate(cells) if math.dist(c, d) * cm <= hit_radius_m + 1e-9] for c in cells]
        self.xyz = [spec.grid.xyz((c + 0.5, r + 0.5)) for c, r in cells]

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


REFERENCE_LABELS = {"knows-mood": "oracle: knows the true distribution"}


def reference_models(spec: GridworldSpec, days: Sequence[ReplayDay], hit_radius_m: float) -> dict:
    """Fresh reference models, keyed as in REFERENCE_LABELS."""
    return {"knows-mood": KnowsMoodOracle(spec, days, hit_radius_m)}


def expected_hit_rates(spec: GridworldSpec, hit_radius_m: float) -> dict[str, dict[str, float]]:
    """The oracle's closed-form Hit@1 and Hit@3, averaged over moods (by weight) and movable objects."""
    picker = _CellPicker(spec, hit_radius_m)
    total = sum(m.weight for m in spec.moods)
    n = len(spec.objects)
    out = {"hit1": 0.0, "hit3": 0.0}
    for obj in spec.objects:
        for mood in spec.moods:
            masses = [mass for _, mass in picker.pick(spec.cell_probabilities(mood.id, obj.id))]
            out["hit1"] += mood.weight / total * masses[0] / n
            out["hit3"] += mood.weight / total * sum(masses) / n
    return {"knows-mood": out}
