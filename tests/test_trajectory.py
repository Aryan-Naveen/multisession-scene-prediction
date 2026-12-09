from random import Random

import pytest

from scene_bench.benchmark import load_replay_days
from scene_bench.datasets.gridworld import cell_of, load_gridworld_spec
from scene_bench.protocol.trajectory import TrajectorySampler, generate_trajectory_plan


@pytest.fixture(scope="module")
def spec():
    return load_gridworld_spec()


def test_walk_steps_between_connected_cells_and_meets_target(spec):
    sampler = TrajectorySampler(spec)
    for seed, target in enumerate((0.125, 0.4, 0.8, 1.0)):
        path, seen = sampler.walk(Random(seed), target)
        assert all(b in spec.steps(a) for a, b in zip(path, path[1:]))
        assert len(seen) >= target * sampler.num_cells
        assert seen == frozenset().union(*(sampler.view(c) for c in path))


def test_view_stays_in_room(spec):
    sampler = TrajectorySampler(spec, sensor_radius=2)
    for cell in spec.walkable_cells:
        assert {spec.room_at(c) for c in sampler.view(cell)} == {spec.room_at(cell)}


def test_plan_is_deterministic_and_coverage_varies(spec):
    a = generate_trajectory_plan(spec, seed=4, full_first_visit=True)
    assert a == generate_trajectory_plan(spec, seed=4, full_first_visit=True)
    assert a[0].coverage == 1.0
    coverages = [v.coverage for s in range(20) for v in generate_trajectory_plan(spec, seed=s)]
    assert min(coverages) < 0.3 and max(coverages) == 1.0


def test_sessions_observe_exactly_the_objects_in_visible_cells():
    for day in load_replay_days(dataset="gridworld", max_days=2):
        for session in day.sessions:
            visible = set(session.visible_cells)
            snapshot = day.timeline.snapshot_at(session.time_minutes)
            spec = load_gridworld_spec()
            expected = {o.id for o in snapshot.objects if cell_of(spec, o) in visible}
            assert {o.id for o in session.observed_objects} == expected
            assert set(session.inspected_room_ids) == {spec.room_at(c) for c in visible}


def test_unseeable_cells_are_rejected(spec):
    with pytest.raises(ValueError, match="sensor radius"):
        TrajectorySampler(spec, sensor_radius=0)
