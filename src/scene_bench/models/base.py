from collections.abc import Mapping
from typing import Protocol

from ..evaluation.records import XYZ, LocationCandidate, VisitContext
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


class ProbabilisticSceneModel(ScenePredictionModel, Protocol):
    """Optional capability: score arrangements with discrete location probabilities.

    The simulation reads it only through ``joint_log_prob``; a model without
    the method has its NLL metrics reported as unsupported. Scoring must not
    change the model's state.
    """

    def joint_log_prob(self, context: VisitContext, locations: Mapping[str, XYZ]) -> float:
        """log P(each given object is in the location bin holding its XYZ), jointly.

        The probability is of the model's own discrete locations (bins), not a
        density over XYZ; unlisted objects are marginalized. Return -inf for a
        location the model gives no mass and raise KeyError for an object it
        does not model.
        """
        ...
