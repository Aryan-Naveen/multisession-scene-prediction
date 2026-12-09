"""Records produced while replaying sessions and scoring predictions."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

from ..datasets.timeline import Object, SceneTimeline
from ..protocol.sessions import Session


@dataclass(frozen=True)
class ReplayDay:
    """One day of ground truth together with the sessions sampled from it."""

    day_id: str
    day_index: int
    timeline: SceneTimeline
    sessions: tuple[Session, ...]
    # Ground truth the model never sees, e.g. {"moods": ...} for a gridworld day.
    metadata: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class LastSeen:
    """The most recent observation of an object."""

    object: Object
    observed_at_minutes: float  # Continuous replay clock
    observed_visit_index: int


@dataclass(frozen=True)
class VisitContext:
    """What is known at one point in the replay, keyed by object ID."""

    day_id: str
    visit_index: int  # Global across days
    time_of_day_minutes: float  # Used to look up the day's snapshot
    time_minutes: float  # Continuous replay clock
    last_seen: Mapping[str, LastSeen]


@dataclass(frozen=True)
class VisitRecord:
    """The context before a visit, what was observed, and the context after."""

    before: VisitContext
    observation: Session
    after: VisitContext


XYZ = tuple[float, float, float]

@dataclass(frozen=True)
class LocationCandidate:
    xyz: XYZ
    confidence: float


@dataclass(frozen=True)
class EvaluationRow:
    day_id: str
    visit_index: int
    phase: Literal["prior", "posterior"]
    object_id: str

    true_xyz: XYZ
    predicted_locations: tuple[LocationCandidate, ...]  # Most likely first. Empty means abstention.

    observed_this_visit: bool
    pred_xyz_error: float | None
    location_nll: float | None