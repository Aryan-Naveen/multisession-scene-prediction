"""Online baseline for recurring object locations."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import floor, isfinite

from ..evaluation.records import XYZ, LocationCandidate, VisitContext
from ..protocol.sessions import Session
from copy import deepcopy


@dataclass
class _LocationBin:
    xyz: XYZ
    count: int = 0


class HistogramModel:
    """Accumulate observed positions per object in a fixed spatial grid."""

    def __init__(self, *, bin_size: float = 0.25) -> None:
        if not isfinite(bin_size) or bin_size <= 0:
            raise ValueError("Bin size must be finite and positive.")
        self.bin_size = bin_size
        self._histograms: dict[str, dict[tuple[int, int, int], _LocationBin]] = {}
        self._session_histogram: dict[str, dict[tuple[int, int, int], _LocationBin]] = {}


    def observe(self, session: Session) -> None:
        """Count the objects detected on this visit."""
        for obj in session.observed_objects:
            x, y, z = obj.position_xyz
            key = (
                floor(x / self.bin_size),
                floor(y / self.bin_size),
                floor(z / self.bin_size),
            )
            bins = self._histograms.setdefault(obj.id, {})
            if key not in bins:
                # Keep a real observed position as the representative.
                bins[key] = _LocationBin(obj.position_xyz)
            bins[key].count += 1

        self._session_histogram = deepcopy(self._histograms)
        for obj in self._histograms.keys():
            if obj in session.observed_objects:
                continue
            obj_hist = self._session_histogram.setdefault(obj, {})
            for key in obj_hist:
                if key in session.visible_cells:
                    obj_hist[key].count = 0
            


    def predict(self, context: VisitContext) -> Mapping[str, tuple[LocationCandidate, ...]]:
        predictions: dict[str, tuple[LocationCandidate, ...]] = {}
        for object_id, bins in self._session_histogram.items():
            total = sum(bin_.count for bin_ in bins.values())
            ranked = sorted(bins.values(), key=lambda bin_: bin_.count, reverse=True)
            predictions[object_id] = tuple(
                LocationCandidate(xyz=bin_.xyz, confidence=bin_.count / total)
                for bin_ in ranked
            )
        return predictions
