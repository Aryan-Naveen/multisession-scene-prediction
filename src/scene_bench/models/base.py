from collections.abc import Mapping
from typing import Protocol

from ..evaluation.records import VisitContext, LocationCandidate



class ScenePredictionModel(Protocol):
    def predict(
        self, context: VisitContext
    ) -> Mapping[str, tuple[LocationCandidate, ...]]:
        """Return each object's candidates in descending confidence order."""
        