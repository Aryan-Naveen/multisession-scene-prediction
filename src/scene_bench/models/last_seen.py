"""Baseline that predicts every object is where it was last seen."""

from collections.abc import Mapping

from ..evaluation.records import LocationCandidate, VisitContext
from ..protocol.sessions import Session


class LastSeenModel:
    """Predict each object's last observed position with full confidence.

    It never predicts a move, so its movement recall is zero and its location
    scores show how much a model gains by anticipating change. Objects never
    seen get no candidates and are scored as abstentions.
    """

    def observe(self, session: Session) -> None:
        """Nothing to store: the context's last-seen map already holds every observation."""

    def predict(self, context: VisitContext) -> Mapping[str, tuple[LocationCandidate, ...]]:
        return {
            object_id: (LocationCandidate(xyz=observation.object.position_xyz, confidence=1.0),)
            for object_id, observation in context.last_seen.items()
        }
