import math

import pytest

from scene_bench.benchmark import load_replay_days, run_benchmark
from scene_bench.datasets.gridworld import (
    GaussianComponent,
    GaussianMixture,
    Grid,
    GridworldSpec,
    Mood,
    MovableObject,
    Rect,
    Room,
    cell_of,
    generate_gridworld_day,
    load_gridworld_spec,
)
from scene_bench.viz.gridworld import render_gridworld_html


@pytest.fixture(scope="module")
def spec():
    return load_gridworld_spec()


def test_default_spec_probabilities_are_normalized(spec):
    for mood in spec.moods:
        for obj in spec.objects:
            assert math.isclose(sum(spec.cell_probabilities(mood.id, obj.id)), 1.0)
    assert spec.room_ids == ("bedroom", "entryway", "kitchen", "living_room")


def test_rooms_must_tile_the_grid():
    grid = Grid(4, 4, 1.0)
    placement = GaussianMixture((GaussianComponent((2, 2), 1.0),))
    with pytest.raises(ValueError, match="tile"):
        GridworldSpec(
            name="gap", grid=grid, rooms=(Room("a", Rect(0, 0, 2, 4)),), fixed_objects=(),
            objects=(MovableObject("o", "o"),), moods=(Mood("m", 1.0, {"o": placement}),),
        )


def test_day_is_deterministic_with_one_snapshot_per_visit(spec):
    times = [500.0, 640.0, 790.0]
    a = generate_gridworld_day(spec, scene_id="x", visit_times=times, seed=3)
    b = generate_gridworld_day(spec, scene_id="x", visit_times=times, seed=3)
    assert a == b
    assert [s.time_minutes for s in a.timeline.snapshots] == times
    assert len(a.moods) == len(times)

    fixed_ids = {f.id for f in spec.fixed_objects}
    first_fixed = {o for o in a.timeline.snapshots[0].objects if o.id in fixed_ids}
    for snapshot in a.timeline.snapshots:
        assert {o for o in snapshot.objects if o.id in fixed_ids} == first_fixed
        for obj in snapshot.objects:
            if obj.id not in fixed_ids:
                assert obj.room_id == spec.room_at(cell_of(spec, obj))


def test_benchmark_runs_on_gridworld():
    result = run_benchmark(dataset="gridworld", max_days=2)
    assert len(result.days) == 2
    for day in result.days:
        assert len(day.metadata["moods"]) == len(day.sessions) == len(day.timeline.snapshots)
    assert result.summaries


def test_world_seed_changes_world_but_not_visit_plan():
    a = load_replay_days(dataset="gridworld", max_days=2, world_seed=0)
    b = load_replay_days(dataset="gridworld", max_days=2, world_seed=1)
    assert [s.time_minutes for d in a for s in d.sessions] == [s.time_minutes for d in b for s in d.sessions]
    assert [d.timeline for d in a] != [d.timeline for d in b]


def test_render_html(spec):
    html = render_gridworld_html(spec, load_replay_days(dataset="gridworld", max_days=1))
    assert html.startswith("<!DOCTYPE html>") and html.count("<svg") > 1
