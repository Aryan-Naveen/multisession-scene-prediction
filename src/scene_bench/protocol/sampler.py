"""Plan visits and generate partial observations from scene timelines.

Two planners live here. ``generate_visit_plan`` is the default room-based schedule:
fixed intervals within one day, random rooms per visit. ``plan_curated_schedule`` is
opt-in (``scene-bench benchmark --schedule-config PATH``): it picks visit times across
all days so the scored visits hit target counts of focus objects away from home, and
``assign_routes`` then gives each visit a named route of spatial patches.
"""

import json
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import dist, exp, floor, isfinite
from pathlib import Path
from random import Random
from statistics import median

from ..datasets.timeline import SceneTimeline
from .sessions import Patch, Session

# One visit-plan entry: (time in minutes, inspected room IDs[, inspected patches]).
VisitPlanEntry = tuple[float, tuple[str, ...]] | tuple[float, tuple[str, ...], tuple[Patch, ...]]


def generate_visit_plan(
    *,
    room_ids: Sequence[str],
    seed: int,
    full_visit_probability: float = 0.2,
    full_first_visit: bool = False,
) -> tuple[tuple[float, tuple[str, ...]], ...]:
    """Schedule visits at fixed intervals and sample rooms for each visit.

    Missing schedule values are drawn once per plan: the first arrival from
    08:00–10:00, the inclusive cutoff from 18:00–20:00, and the interval
    from 90–150 minutes. Supply exact values to override those draws.

    Each visit independently has a chance of covering every room. Partial
    visits sample a nonempty proper subset. A one-room scene always has
    full coverage. Set full_first_visit to make the first visit cover every
    room regardless of that chance; later visits are unchanged for a given
    seed. Supply the known room IDs in a consistent order.
    """
    rng = Random(seed)
    first_arrival_minutes = rng.randint(8 * 60, 10 * 60)
    last_arrival_minutes = rng.randint(18 * 60, 20 * 60)
    interval_minutes = rng.randint(90, 150)

    if not isfinite(first_arrival_minutes) or not isfinite(last_arrival_minutes):
        raise ValueError("Arrival bounds must be finite.")
    if not isfinite(interval_minutes) or interval_minutes <= 0:
        raise ValueError("Arrival interval must be finite and positive.")
    if not 0 <= full_visit_probability <= 1:
        raise ValueError("Full visit probability must be between zero and one.")

    rooms = tuple(room_ids)
    if not rooms or len(set(rooms)) != len(rooms):
        raise ValueError("Supply a nonempty list of distinct room IDs.")

    span_minutes = last_arrival_minutes - first_arrival_minutes
    visit_count = floor(span_minutes / interval_minutes) + 1
    visit_plan: list[tuple[float, tuple[str, ...]]] = []
    for index in range(visit_count):
        arrival = first_arrival_minutes + index * interval_minutes
        inspected_room_ids = rooms
        if len(rooms) > 1 and rng.random() >= full_visit_probability:
            room_count = rng.randint(1, len(rooms) - 1)
            inspected_room_ids = tuple(rng.sample(rooms, room_count))
        if full_first_visit and index == 0:
            # Override after drawing, so later visits match the unforced plan.
            inspected_room_ids = rooms
        visit_plan.append((arrival, inspected_room_ids))
    return tuple(visit_plan)


def generate_sessions(
    timeline: SceneTimeline,
    visit_plan: Iterable[VisitPlanEntry],
) -> tuple[Session, ...]:
    """Build one session per (time in minutes, inspected room IDs[, patches]) entry.

    Pass visits in chronological order. Each visit uses the most recent
    snapshot at or before its timestamp. The plan can include any number
    of rooms, including an empty tuple or every room in the scene. An
    object is observed if it is in an inspected room or inside an
    inspected patch; the rest of a patch's room stays unobserved.
    """
    sessions: list[Session] = []
    for time_minutes, inspected_room_ids, *rest in visit_plan:
        patches = tuple(rest[0]) if rest else ()
        snapshot = timeline.snapshot_at(time_minutes)
        inspected = frozenset(inspected_room_ids)
        observed_objects = tuple(
            obj for obj in snapshot.objects
            if obj.room_id in inspected or any(p.contains(obj.position_xyz) for p in patches)
        )
        sessions.append(
            Session(
                time_minutes=time_minutes,
                inspected_room_ids=inspected_room_ids,
                observed_objects=observed_objects,
                inspected_patches=patches,
            )
        )
    return tuple(sessions)


def full_map_session(timeline: SceneTimeline, time_minutes: float) -> Session:
    """A session that observes every object present in the snapshot, with or without a room."""
    snapshot = timeline.snapshot_at(time_minutes)
    rooms = tuple(sorted({obj.room_id for obj in snapshot.objects if obj.room_id is not None}))
    return Session(time_minutes=time_minutes, inspected_room_ids=rooms, observed_objects=snapshot.objects)


# --------------------------------------------------------------------------- #
# Curated schedule (opt-in)
# --------------------------------------------------------------------------- #

BUCKETS = ("0", "1", "2+")  # focus objects away from home


def away_bucket(away_count: int) -> str:
    return "0" if away_count == 0 else "1" if away_count == 1 else "2+"


def _minutes(value, name: str) -> float:
    """HH:MM or a number of minutes from midnight."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str) and ":" in value:
        hours, mins = value.split(":")
        return int(hours) * 60 + float(mins)
    raise ValueError(f"`{name}` must be HH:MM or minutes, got {value!r}")


@dataclass(frozen=True)
class CuratedScheduleConfig:
    """Settings for ``plan_curated_schedule`` and ``assign_routes``, loaded from JSON."""

    name: str
    dataset: str
    household: str
    split: str
    focus_objects: dict[str, str]  # object id -> name
    home_time: float  # each day's placement at this time is "home"
    init_time: float  # first day's unscored full-map visit
    earliest_start: float
    latest_start: float
    candidate_step_minutes: float
    stability_window_minutes: float
    xyz_tolerance: float
    target_scored_visits: int
    bucket_targets: dict[str, int]
    min_gap_minutes: float
    preferred_gap_minutes: float
    seed: int
    search_iterations: int
    route_seed: int
    patches: dict[str, Patch]
    routes: dict[str, tuple[str, ...]]
    raw: dict


def load_schedule_config(path: str | Path) -> CuratedScheduleConfig:
    raw = json.loads(Path(path).read_text())
    try:
        patches = {
            pid: Patch(id=pid, label=p.get("label", pid), min_xyz=tuple(p["min_xyz"]), max_xyz=tuple(p["max_xyz"]))
            for pid, p in raw["patches"].items()
        }
        routes = {name: tuple(ids) for name, ids in raw["routes"].items()}
        config = CuratedScheduleConfig(
            name=raw.get("name", Path(path).stem),
            dataset=raw.get("dataset", "homer-plus"),
            household=raw["household"],
            split=raw["split"],
            focus_objects={str(k): v for k, v in raw["focus_objects"].items()},
            home_time=_minutes(raw.get("home_time", "06:00"), "home_time"),
            init_time=_minutes(raw.get("init_time", "06:00"), "init_time"),
            earliest_start=_minutes(raw["earliest_start"], "earliest_start"),
            latest_start=_minutes(raw["latest_start"], "latest_start"),
            candidate_step_minutes=float(raw.get("candidate_step_minutes", 5)),
            stability_window_minutes=float(raw.get("stability_window_minutes", 15)),
            xyz_tolerance=float(raw["xyz_tolerance"]),
            target_scored_visits=int(raw["target_scored_visits"]),
            bucket_targets={b: int(raw["bucket_targets"][b]) for b in BUCKETS},
            min_gap_minutes=float(raw["min_gap_minutes"]),
            preferred_gap_minutes=float(raw["preferred_gap_minutes"]),
            seed=int(raw.get("seed", 0)),
            search_iterations=int(raw.get("search_iterations", 30000)),
            route_seed=int(raw.get("route_seed", 0)),
            patches=patches,
            routes=routes,
            raw=raw,
        )
    except KeyError as exc:
        raise ValueError(f"{path}: missing schedule config field {exc}") from None
    problems = []
    if set(raw["bucket_targets"]) != set(BUCKETS):
        problems.append(f"`bucket_targets` must have exactly the keys {list(BUCKETS)}")
    if sum(config.bucket_targets.values()) != config.target_scored_visits:
        problems.append("`bucket_targets` must add up to `target_scored_visits`")
    if not config.focus_objects:
        problems.append("`focus_objects` must not be empty")
    if config.candidate_step_minutes <= 0 or config.stability_window_minutes < 0 or config.xyz_tolerance < 0:
        problems.append("candidate step must be positive; stability window and tolerance nonnegative")
    if not 0 < config.min_gap_minutes <= config.preferred_gap_minutes:
        problems.append("need 0 < `min_gap_minutes` <= `preferred_gap_minutes`")
    if config.earliest_start > config.latest_start:
        problems.append("`earliest_start` is after `latest_start`")
    if not routes or any(not ids for ids in routes.values()):
        problems.append("`routes` must name at least one route, each with at least one patch")
    unknown = sorted({pid for ids in routes.values() for pid in ids} - patches.keys())
    if unknown:
        problems.append(f"routes use unknown patches: {unknown}")
    if problems:
        raise ValueError(f"Invalid schedule config {path}:\n" + "\n".join(f"  - {p}" for p in problems))
    return config


@dataclass(frozen=True)
class CuratedDay:
    """One day for the curated planner: ground truth plus a placement lookup for "away from home"."""

    timeline: SceneTimeline
    placement_at: Callable[[float], Mapping[str, Hashable]]  # object id -> comparable placement


@dataclass(frozen=True)
class Candidate:
    day_index: int
    time_minutes: float
    away_ids: tuple[str, ...]  # focus objects whose placement differs from home

    @property
    def bucket(self) -> str:
        return away_bucket(len(self.away_ids))


@dataclass(frozen=True)
class PlannedVisit:
    day_index: int
    time_minutes: float
    away_ids: tuple[str, ...]
    initialization: bool = False
    route: str | None = None
    patch_ids: tuple[str, ...] = ()

    @property
    def bucket(self) -> str | None:
        return None if self.initialization else away_bucket(len(self.away_ids))


@dataclass(frozen=True)
class CuratedPlan:
    """A chronological schedule (initialization first) and how it compares to the targets."""

    visits: tuple[PlannedVisit, ...]
    candidate_counts: dict[str, int]  # eligible candidates per bucket
    achieved: dict[str, int]
    shortfall: dict[str, int]  # target minus achieved, when positive
    gaps_minutes: tuple[float, ...]  # consecutive same-day gaps, initialization included


def layout_is_static(timeline: SceneTimeline, start: float, window: float, tolerance: float) -> bool:
    """True if every snapshot in [start, start + window] matches the layout at start.

    Snapshots inside the window are checked as well as the endpoints, so an object that
    moves and comes back within the window fails the check.
    """
    end = start + window
    reference = {o.id: o.position_xyz for o in timeline.snapshot_at(start).objects}
    checked = [s for s in timeline.snapshots if start < s.time_minutes <= end]
    checked.append(timeline.snapshot_at(end))
    for snapshot in checked:
        if len(snapshot.objects) != len(reference):
            return False
        for obj in snapshot.objects:
            xyz = reference.get(obj.id)
            if xyz is None or dist(xyz, obj.position_xyz) > tolerance:
                return False
    return True


def away_from_home(day: CuratedDay, time: float, focus_ids: Iterable[str], home_time: float) -> tuple[str, ...]:
    home, now = day.placement_at(home_time), day.placement_at(time)
    return tuple(o for o in focus_ids if now.get(o) != home.get(o))


def enumerate_candidates(days: Sequence[CuratedDay], config: CuratedScheduleConfig) -> list[Candidate]:
    """Every start on the candidate grid whose layout stays static for the stability window."""
    focus = sorted(config.focus_objects)
    candidates = []
    for day_index, day in enumerate(days):
        last = day.timeline.snapshots[-1].time_minutes
        time = config.earliest_start
        while time <= config.latest_start and time + config.stability_window_minutes <= last:
            if layout_is_static(day.timeline, time, config.stability_window_minutes, config.xyz_tolerance):
                candidates.append(Candidate(day_index, time, away_from_home(day, time, focus, config.home_time)))
            time += config.candidate_step_minutes
    return candidates


def plan_curated_schedule(days: Sequence[CuratedDay], config: CuratedScheduleConfig) -> CuratedPlan:
    """Choose scored visit times across all days with a seeded annealing search.

    The bucket counts are targets, not hard constraints: the search minimizes the total
    deviation from them first, then the squared relative deviation of every same-day gap
    from the preferred gap. Gaps below ``min_gap_minutes`` (including to the first day's
    initialization visit) are never allowed. The plan never depends on a model.
    """
    if not days:
        raise ValueError("The curated planner needs at least one day.")
    candidates = enumerate_candidates(days, config)
    init = PlannedVisit(day_index=0, time_minutes=config.init_time, away_ids=(), initialization=True)
    chosen = _anneal(candidates, init, config)
    visits = (init, *sorted((candidates[i] for i in chosen), key=lambda c: (c.day_index, c.time_minutes)))
    visits = tuple(
        v if isinstance(v, PlannedVisit) else PlannedVisit(v.day_index, v.time_minutes, v.away_ids) for v in visits
    )
    achieved = {b: sum(1 for v in visits if v.bucket == b) for b in BUCKETS}
    return CuratedPlan(
        visits=visits,
        candidate_counts={b: sum(1 for c in candidates if c.bucket == b) for b in BUCKETS},
        achieved=achieved,
        shortfall={b: max(config.bucket_targets[b] - achieved[b], 0) for b in BUCKETS},
        gaps_minutes=tuple(_gaps([(v.day_index, v.time_minutes) for v in visits])),
    )


def _gaps(day_times: Iterable[tuple[int, float]]) -> list[float]:
    ordered = sorted(day_times)
    return [b[1] - a[1] for a, b in zip(ordered, ordered[1:]) if a[0] == b[0]]


def _anneal(candidates: Sequence[Candidate], init: PlannedVisit, config: CuratedScheduleConfig) -> set[int]:
    rng = Random(config.seed)
    targets = config.bucket_targets
    min_gap, preferred = config.min_gap_minutes, config.preferred_gap_minutes
    by_day: dict[int, list[int]] = {}
    for i, c in enumerate(candidates):
        by_day.setdefault(c.day_index, []).append(i)

    def feasible(index: int, chosen: set[int]) -> bool:
        c = candidates[index]
        if c.day_index == init.day_index and abs(c.time_minutes - init.time_minutes) < min_gap:
            return False
        return all(
            abs(candidates[j].time_minutes - c.time_minutes) >= min_gap
            for j in chosen if candidates[j].day_index == c.day_index
        )

    def cost(chosen: set[int]) -> float:
        counts = dict.fromkeys(BUCKETS, 0)
        for i in chosen:
            counts[candidates[i].bucket] += 1
        quota = sum(abs(counts[b] - targets[b]) for b in BUCKETS)
        times = [(init.day_index, init.time_minutes)] + [
            (candidates[i].day_index, candidates[i].time_minutes) for i in chosen
        ]
        spacing = sum(((g - preferred) / preferred) ** 2 for g in _gaps(times))
        return 10.0 * quota + spacing

    # Greedy start: scarcest bucket first, random order within a bucket.
    chosen: set[int] = set()
    for bucket in sorted(BUCKETS, key=lambda b: sum(c.bucket == b for c in candidates) - targets[b]):
        pool = [i for i, c in enumerate(candidates) if c.bucket == bucket]
        rng.shuffle(pool)
        added = 0
        for i in pool:
            if added >= targets[bucket]:
                break
            if feasible(i, chosen):
                chosen.add(i)
                added += 1

    current = best = cost(chosen)
    best_set = set(chosen)
    iterations = max(config.search_iterations, 1)
    t_start, t_end = 3.0, 0.01
    for step in range(iterations):
        temperature = t_start * (t_end / t_start) ** (step / iterations)
        proposal = set(chosen)
        move = rng.random()
        if move < 0.15 or not proposal:  # add
            i = rng.randrange(len(candidates)) if candidates else None
            if i is None or i in proposal or not feasible(i, proposal):
                continue
            proposal.add(i)
        elif move < 0.25:  # remove
            proposal.remove(rng.choice(sorted(proposal)))
        else:  # replace one visit, half the time with a nearby start on the same day
            old = rng.choice(sorted(proposal))
            proposal.remove(old)
            if move < 0.6:
                day = by_day[candidates[old].day_index]
                nearby = [j for j in day if abs(candidates[j].time_minutes - candidates[old].time_minutes) <= 60]
                new = rng.choice(nearby)
            else:
                new = rng.randrange(len(candidates))
            if new in proposal or not feasible(new, proposal):
                continue
            proposal.add(new)
        proposed = cost(proposal)
        if proposed <= current or rng.random() < exp((current - proposed) / temperature):
            chosen, current = proposal, proposed
            if current < best:
                best, best_set = current, set(chosen)
    return best_set


def assign_routes(plan: CuratedPlan, config: CuratedScheduleConfig) -> CuratedPlan:
    """Give every scored visit a route, drawn with its own RNG after the times are fixed."""
    rng = Random(config.route_seed)
    names = sorted(config.routes)
    visits = []
    for visit in plan.visits:
        if visit.initialization:
            visits.append(visit)
            continue
        route = rng.choice(names)
        visits.append(PlannedVisit(visit.day_index, visit.time_minutes, visit.away_ids, False, route,
                                   config.routes[route]))
    return CuratedPlan(tuple(visits), plan.candidate_counts, plan.achieved, plan.shortfall, plan.gaps_minutes)


def curated_sessions(days: Sequence[CuratedDay], plan: CuratedPlan, config: CuratedScheduleConfig
                     ) -> list[tuple[Session, ...]]:
    """Sessions per day: the full-map initialization from the snapshot, then patch visits."""
    per_day: list[list[Session]] = [[] for _ in days]
    for visit in plan.visits:
        timeline = days[visit.day_index].timeline
        if visit.initialization:
            per_day[visit.day_index].append(full_map_session(timeline, visit.time_minutes))
        else:
            patches = tuple(config.patches[p] for p in visit.patch_ids)
            per_day[visit.day_index].extend(generate_sessions(timeline, [(visit.time_minutes, (), patches)]))
    return [tuple(sessions) for sessions in per_day]


def gap_distribution(gaps: Sequence[float], min_gap: float, preferred: float) -> dict:
    """Summary of same-day gaps between consecutive visit starts."""
    edges = [min_gap, preferred - 15, preferred + 15, preferred + 60]
    labels = [f"{edges[0]:g}-{edges[1]:g}", f"{edges[1]:g}-{edges[2]:g}", f"{edges[2]:g}-{edges[3]:g}",
              f">={edges[3]:g}"]
    bins = dict.fromkeys(labels, 0)
    for g in gaps:
        index = sum(g >= e for e in edges[1:])
        bins[labels[index]] += 1
    return {
        "count": len(gaps),
        "min": min(gaps) if gaps else None,
        "median": median(gaps) if gaps else None,
        "max": max(gaps) if gaps else None,
        "bins_minutes": bins,
    }