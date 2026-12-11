"""Records produced while replaying sessions and scoring predictions."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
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


# How a -log p score came out. Only "ok" carries a number; "infinite" is a
# zero probability (infinite NLL), kept distinct from a model that cannot
# score ("unsupported"), a query with nothing in it ("no_targets"), and NaN
# or a probability above one ("invalid").
ScoreStatus = Literal["ok", "infinite", "unsupported", "no_targets", "invalid"]


@dataclass(frozen=True)
class JointScore:
    """-log p of the true arrangement of one visit's hidden scored objects, together.

    ``object_ids`` are the scored objects not observed on the visit; the same
    subset is scored before the visit (prior) and after it (posterior).
    """

    object_ids: tuple[str, ...]
    status: ScoreStatus
    nll: float | None = None  # Finite, and only when status is "ok".
    detail: str = ""  # Why a score is missing, e.g. an object outside the model's catalog.


@dataclass(frozen=True)
class VisitRecord:
    """The context before a visit, what was observed, and the context after."""

    before: VisitContext
    observation: Session
    after: VisitContext
    # Keyed by phase. Empty for the unscored initialization visit and for runs
    # saved before joint scoring existed.
    joint_scores: Mapping[str, JointScore] = field(default_factory=dict)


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
    location_nll: float | None  # -log P(true location's bin); finite, set only when the status is "ok".
    # Rows saved before probability scoring existed read as "unsupported".
    location_nll_status: ScoreStatus = "unsupported"


def to_json(value):
    """Dataclasses, mappings and sequences as plain JSON values.

    Non-finite floats become the strings "inf", "-inf" and "nan" (JSON has no
    such numbers), so an infinite loss stays distinct from a missing one (null).
    """
    if is_dataclass(value):
        return {f.name: to_json(getattr(value, f.name)) for f in fields(value) if not f.name.startswith("_")}
    if isinstance(value, Mapping):
        return {str(k): to_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")
    return value