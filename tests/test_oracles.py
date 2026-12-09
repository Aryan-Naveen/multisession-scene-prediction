import dataclasses

import pytest

from scene_bench.benchmark import evaluate, load_replay_days
from scene_bench.datasets.gridworld import generate_gridworld_day, load_gridworld_spec
from scene_bench.evaluation.metrics import pool_visits
from scene_bench.models.oracles import expected_hit_rates, reference_models

THREE = "configs/gridworld/three_moods.json"


@pytest.fixture(scope="module")
def pooled():
    spec = load_gridworld_spec(THREE)
    days = load_replay_days(dataset="gridworld", gridworld_config=THREE, max_days=7)
    movable = [o.id for o in spec.objects]
    models = {"histogram": "histogram", **reference_models(spec, days, 1.0)}
    out = {}
    for name, model in models.items():
        r = evaluate(model, days, scored_objects=movable)
        out[name] = {ph: pool_visits(r.summaries, r.evaluation_rows, ph) for ph in ("prior", "posterior")}
    return out


def test_oracles_order_as_ceilings(pooled):
    for phase in ("prior", "posterior"):
        assert pooled["knows-mood"][phase]["hit1"] >= pooled["infers-mood"][phase]["hit1"]
        assert pooled["knows-mood"][phase]["hit1"] > pooled["histogram"][phase]["hit1"]
    # Before a visit nothing of it is seen, so inferring the mood equals not inferring it.
    assert pooled["infers-mood"]["prior"] == pooled["mood-blind"]["prior"]
    assert pooled["infers-mood"]["posterior"]["hit1"] > pooled["mood-blind"]["posterior"]["hit1"]


def test_realized_oracles_match_closed_form(pooled):
    expected = expected_hit_rates(load_gridworld_spec(THREE), 1.0)
    for name in ("knows-mood", "mood-blind"):
        assert abs(pooled[name]["prior"]["hit1"] - expected[name]["hit1"]) < 0.1


def test_one_mood_has_no_gap_to_close():
    expected = expected_hit_rates(load_gridworld_spec("configs/gridworld/one_mood.json"), 1.0)
    assert expected["knows-mood"] == expected["mood-blind"]


def test_mood_persistence_keeps_moods():
    spec = load_gridworld_spec(THREE)
    times = [480.0 + 10 * i for i in range(200)]

    def switches(s):
        moods = generate_gridworld_day(s, scene_id="x", visit_times=times, seed=1).moods
        return sum(a != b for a, b in zip(moods, moods[1:]))

    assert switches(dataclasses.replace(spec, mood_persistence=0.9)) < switches(spec) / 3
