"""Online count baselines for recurring object locations.

``HistogramModel`` counts each object's detections per candidate location of a
``SceneAdapter`` (one grid cell in a gridworld) and is probabilistic: its prior
is the smoothed counts, and after a visit its posterior multiplies them by the
visit's evidence, the adapter's observation likelihoods. A detection fixes an
object's location; a searched cell without the object is ruled out. Objects are
independent, so its joint log probability is the sum of its marginals and its
joint gain is zero by construction: a reference for models that couple objects.

``BinnedHistogramModel`` is the dataset-agnostic version for room-level data
(HOMER+): counts in fixed spatial bins, with inspected rooms as the negative
evidence. It ranks locations but does not score probabilities.
"""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from math import floor, isfinite, log

import numpy as np

from ..evaluation.records import XYZ, LocationCandidate, VisitContext
from ..protocol.sessions import Session
from .latent_map import FloatArray, SceneAdapter


class HistogramModel:
    """Per-object Dirichlet-smoothed counts over the adapter's locations.

    Prior for a visit: P(X_i = c) = (n_ic + alpha) / sum_c' (n_ic' + alpha),
    with n_ic the visits on which object i was detected at c. Posterior for the
    visit just observed: the prior times the adapter's likelihood L[i, c],
    renormalized. ``alpha`` > 0 gives every location some mass, so an object
    found somewhere new has a finite NLL and a search can never rule out every
    location; ``alpha`` = 0 is the raw histogram, whose zero-probability cells
    score as infinite NLL (and an object whose every counted cell was searched
    gets no candidates).
    """

    def __init__(self, *, scene: SceneAdapter, alpha: float = 0.1) -> None:
        if not isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be finite and nonnegative.")
        self._scene = scene
        self._object_ids = tuple(scene.object_ids)
        self._object_index = {object_id: i for i, object_id in enumerate(self._object_ids)}
        self._location_xyz = np.array(scene.location_xyz, dtype=np.float64)
        self.alpha = alpha
        n, k = len(self._object_ids), len(self._location_xyz)
        self._counts = np.zeros((n, k), dtype=np.float64)
        # Visit on which each (object, location) was first seen: ties in count rank by it, as before.
        self._first_seen = np.full((n, k), np.inf)
        self._n_observed = 0
        self._posterior: FloatArray | None = None  # [N, K], for visit _n_observed - 1.

    def observe(self, session: Session) -> None:
        """Count this visit's detections, then condition on its evidence for the posterior."""
        likelihoods = np.asarray(self._scene.observation_likelihoods(session), dtype=np.float64)
        for obj in session.observed_objects:
            i = self._object_index.get(obj.id)
            if i is None:
                continue  # Not modeled, e.g. furniture.
            c = self._scene.location_index(obj.position_xyz)
            self._counts[i, c] += 1
            self._first_seen[i, c] = min(self._first_seen[i, c], self._n_observed)
        weights = self._prior() * likelihoods
        totals = weights.sum(axis=1, keepdims=True)
        # A row with no mass left (alpha = 0, every counted cell searched) stays all zero: no prediction.
        self._posterior = np.divide(weights, totals, out=np.zeros_like(weights), where=totals > 0)
        self._n_observed += 1

    def _prior(self) -> FloatArray:
        smoothed = self._counts + self.alpha
        totals = smoothed.sum(axis=1, keepdims=True)
        return np.divide(smoothed, totals, out=np.zeros_like(smoothed), where=totals > 0)

    def _distribution_for(self, context: VisitContext) -> FloatArray:
        """The current visit's posterior, or the next visit's prior."""
        if self._posterior is not None and context.visit_index == self._n_observed - 1:
            return self._posterior
        if context.visit_index == self._n_observed:
            return self._prior()
        raise ValueError(f"Unsupported visit index {context.visit_index}; "
                         f"{self._n_observed} visit(s) observed so far.")

    def predict(self, context: VisitContext) -> Mapping[str, tuple[LocationCandidate, ...]]:
        probs = self._distribution_for(context)
        predictions = {}
        for i, object_id in enumerate(self._object_ids):
            ranked = sorted(np.flatnonzero(probs[i] > 0), key=lambda c: (-probs[i, c], self._first_seen[i, c], c))
            predictions[object_id] = tuple(
                LocationCandidate(xyz=tuple(float(v) for v in self._location_xyz[c]), confidence=float(probs[i, c]))
                for c in ranked
            )
        return predictions

    def joint_log_prob(self, context: VisitContext, locations: Mapping[str, XYZ]) -> float:
        """Sum of the marginal log probabilities: the objects are independent given the counts."""
        unknown = set(locations).difference(self._object_index)
        if unknown:
            raise KeyError(f"Unknown object IDs: {sorted(unknown)}")
        probs = self._distribution_for(context)
        total = 0.0
        for object_id, xyz in locations.items():
            c = self._scene.location_index(xyz)
            p = 0.0 if c is None else float(probs[self._object_index[object_id], c])
            if p <= 0.0:
                return float("-inf")
            total += log(p)
        return total


@dataclass
class _LocationBin:
    xyz: XYZ
    room_id: str | None
    count: int = 0


class BinnedHistogramModel:
    """Accumulate observed positions per object in a fixed spatial grid (room-level datasets).

    After a visit, an object it did not see loses the bins in the rooms it
    inspected, and an object it saw is predicted where it was seen. Sessions
    with cell-level visibility (gridworld) need ``HistogramModel`` instead.
    """

    def __init__(self, *, bin_size: float = 0.25) -> None:
        if not isfinite(bin_size) or bin_size <= 0:
            raise ValueError("Bin size must be finite and positive.")
        self.bin_size = bin_size
        self._histograms: dict[str, dict[tuple[int, int, int], _LocationBin]] = {}
        self._posterior: dict[str, dict[tuple[int, int, int], _LocationBin]] = {}
        self._n_observed = 0

    def _key(self, xyz: XYZ) -> tuple[int, int, int]:
        return tuple(floor(v / self.bin_size) for v in xyz)

    def observe(self, session: Session) -> None:
        """Count the objects detected on this visit, then apply its room-level evidence."""
        if session.visible_cells:
            raise ValueError("BinnedHistogramModel cannot map visible cells to bins; "
                             "use HistogramModel with the dataset's SceneAdapter.")
        seen = {obj.id: obj for obj in session.observed_objects}
        for obj in session.observed_objects:
            bins = self._histograms.setdefault(obj.id, {})
            key = self._key(obj.position_xyz)
            if key not in bins:
                bins[key] = _LocationBin(obj.position_xyz, obj.room_id)  # A real observed position.
            bins[key].count += 1

        inspected = set(session.inspected_room_ids)
        self._posterior = deepcopy(self._histograms)
        for object_id, bins in self._posterior.items():
            if object_id in seen:
                key = self._key(seen[object_id].position_xyz)
                self._posterior[object_id] = {key: _LocationBin(seen[object_id].position_xyz, None, 1)}
            else:
                self._posterior[object_id] = {k: b for k, b in bins.items() if b.room_id not in inspected}
        self._n_observed += 1

    def predict(self, context: VisitContext) -> Mapping[str, tuple[LocationCandidate, ...]]:
        current = context.visit_index == self._n_observed - 1
        histograms = self._posterior if current else self._histograms
        predictions: dict[str, tuple[LocationCandidate, ...]] = {}
        for object_id, bins in histograms.items():
            total = sum(bin_.count for bin_ in bins.values())
            ranked = sorted(bins.values(), key=lambda bin_: bin_.count, reverse=True)
            predictions[object_id] = tuple(
                LocationCandidate(xyz=bin_.xyz, confidence=bin_.count / total) for bin_ in ranked
            )
        return predictions
