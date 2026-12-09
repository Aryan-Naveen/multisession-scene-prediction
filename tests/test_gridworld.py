import math

import pytest

from scene_bench.benchmark import evaluate, load_replay_days, run_benchmark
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
from scene_bench.viz.gridworld import prediction_layer, render_gridworld_html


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
    days = load_replay_days(dataset="gridworld", max_days=2)
    results = {}
    for model in ("last-seen", "histogram"):
        result = evaluate(model, days)
        results[model] = (result.visit_records, result.evaluation_rows)
    html = render_gridworld_html(spec, days, results)
    assert html.startswith("<!DOCTYPE html>") and "__" not in html.split("<script>")[0]
    assert html.count('class="frame"') == sum(len(d.sessions) for d in days)
    for model in results:
        assert f'data-key="{model}|posterior"' in html and f'data-key="{model}|prior"' in html


def test_prediction_layer_skips_objects_seen_this_visit(spec):
    days = load_replay_days(dataset="gridworld", max_days=2)
    rows = [r for r in evaluate("last-seen", days).evaluation_rows if r.phase == "posterior"]
    visit = next(v for v in {r.visit_index for r in rows} if any(r.observed_this_visit for r in rows if r.visit_index == v))
    visit_rows = [r for r in rows if r.visit_index == visit]
    movable = {o.id for o in spec.objects}
    unseen = [r for r in visit_rows if r.object_id in movable and not r.observed_this_visit]
    layer = prediction_layer(spec, visit_rows, phase="posterior", hit_radius_m=1.0, cell=20, key="k")
    assert layer.count("predicted here") == len(unseen)


def test_experiment_writes_every_artifact(tmp_path):
    from scene_bench.experiment import GridworldExperiment, run_gridworld_experiment

    config = "configs/gridworld/two_moods_simple.json"
    report = run_gridworld_experiment(GridworldExperiment(config=config, days=2), tmp_path)
    for name in ("settings.json", "config.json", "dataset.json", "report.json", "viewer.html"):
        assert (tmp_path / name).is_file()
    for model in report["models"]:
        assert (tmp_path / model / "summaries.json").is_file()
    assert report["dataset"]["name"] == "two-moods-simple"
    assert set(report["models"]["histogram"]) == {"prior", "posterior"}
    assert set(report["references"]) == {"knows-mood", "infers-mood", "mood-blind"}
    assert (tmp_path / "knows-mood" / "summaries.json").is_file()
