"""Replay sampled sessions through a model and score its predictions."""

from collections.abc import Mapping, Sequence
from math import dist
from types import MappingProxyType
from typing import Literal

from ..datasets.timeline import Snapshot
from ..models.base import ScenePredictionModel
from ..protocol.sessions import Session
from .records import (
    EvaluationRow,
    LastSeen,
    LocationCandidate,
    ReplayDay,
    VisitContext,
    VisitRecord,
)

MINUTES_PER_DAY = 1440


class Simulation:
    """Replay days of sessions in order, querying the model before and after each visit.

    The first session of the first day is a full-map initialization visit: it
    seeds the last-seen map and is not scored. Every later visit is scored
    twice, once before its observations are applied ("prior") and once after
    ("posterior"); the model's ``observe`` is called in between, and on the
    initialization visit. The model, last-seen map and visit index carry across days.
    """

    def __init__(self, model: ScenePredictionModel, days: Sequence[ReplayDay]) -> None:
        self.model = model
        self.days = tuple(days)

    def run(self) -> tuple[list[VisitRecord], list[EvaluationRow]]:
        if not self.days or not self.days[0].sessions:
            raise ValueError(
                "The first day must contain a full-map initialization session."
            )

        visit_records: list[VisitRecord] = []
        evaluation_rows: list[EvaluationRow] = []
        last_seen: dict[str, LastSeen] = {}
        visit_index = 0
        previous_clock = float("-inf")

        for day in self.days:
            for session in day.sessions:
                clock = day.day_index * MINUTES_PER_DAY + session.time_minutes
                if clock < previous_clock:
                    raise ValueError(
                        f"Visits are not chronological: day {day.day_id!r} has a session "
                        f"at replay minute {clock}, before minute {previous_clock}."
                    )
                previous_clock = clock

                snapshot = day.timeline.snapshot_at(session.time_minutes)
                before = _context(day, visit_index, session, clock, last_seen)

                if visit_index == 0:
                    _check_full_map(day, session, snapshot)
                    _apply_observations(last_seen, session, clock, visit_index)
                    self.model.observe(session)
                    after = _context(day, visit_index, session, clock, last_seen)
                else:
                    evaluation_rows += _score(
                        day, visit_index, "prior", self.model.predict(before), session, snapshot
                    )
                    _apply_observations(last_seen, session, clock, visit_index)
                    self.model.observe(session)
                    after = _context(day, visit_index, session, clock, last_seen)
                    evaluation_rows += _score(
                        day, visit_index, "posterior", self.model.predict(after), session, snapshot
                    )

                visit_records.append(VisitRecord(before=before, observation=session, after=after))
                visit_index += 1

        return visit_records, evaluation_rows


def _context(
    day: ReplayDay,
    visit_index: int,
    session: Session,
    clock: float,
    last_seen: Mapping[str, LastSeen],
) -> VisitContext:
    """Build a context holding its own read-only copy of the last-seen map."""
    return VisitContext(
        day_id=day.day_id,
        visit_index=visit_index,
        time_of_day_minutes=session.time_minutes,
        time_minutes=clock,
        last_seen=MappingProxyType(dict(last_seen)),
    )


def _check_full_map(day: ReplayDay, session: Session, snapshot: Snapshot) -> None:
    observed = {obj.id for obj in session.observed_objects}
    expected = {obj.id for obj in snapshot.objects}
    if observed != expected:
        missing = sorted(expected - observed)
        unexpected = sorted(observed - expected)
        raise ValueError(
            f"The initialization session on day {day.day_id!r} at minute "
            f"{session.time_minutes} must observe exactly the objects in the snapshot. "
            f"Missing: {missing}. Not in snapshot: {unexpected}."
        )


def _apply_observations(
    last_seen: dict[str, LastSeen], session: Session, clock: float, visit_index: int
) -> None:
    for obj in session.observed_objects:
        last_seen[obj.id] = LastSeen(
            object=obj, observed_at_minutes=clock, observed_visit_index=visit_index
        )


def _score(
    day: ReplayDay,
    visit_index: int,
    phase: Literal["prior", "posterior"],
    predictions: Mapping[str, tuple[LocationCandidate, ...]],
    session: Session,
    snapshot: Snapshot,
) -> list[EvaluationRow]:
    observed_ids = {obj.id for obj in session.observed_objects}
    rows = []
    for obj in snapshot.objects:
        candidates = tuple(predictions.get(obj.id, ()))
        rows.append(
            EvaluationRow(
                day_id=day.day_id,
                visit_index=visit_index,
                phase=phase,
                object_id=obj.id,
                true_xyz=obj.position_xyz,
                predicted_locations=candidates,
                observed_this_visit=obj.id in observed_ids,
                pred_xyz_error=dist(candidates[0].xyz, obj.position_xyz) if candidates else None,
                location_nll=None,  # Ranked candidates carry no density.
            )
        )
    return rows
