from collections.abc import Mapping
from typing import Protocol

from ..evaluation.records import LocationCandidate, VisitContext
from ..protocol.sessions import Session


class ScenePredictionModel(Protocol):
    """A model replayed by the simulation, visit by visit, in chronological order.

    For every scored visit the simulation calls ``predict`` (prior), then ``observe``
    with that visit's session, then ``predict`` again (posterior). The unscored
    initialization visit is only observed. A model may keep its own state from
    ``observe`` or rely on the last-seen map in the context.
    """

    def observe(self, session: Session) -> None:
        """Update the model with one visit: its coverage (inspected rooms and patches) and the objects seen."""
        ...

    def predict(
        self, context: VisitContext
    ) -> Mapping[str, tuple[LocationCandidate, ...]]:
        """Return each object's candidates in descending confidence order."""
        ...
