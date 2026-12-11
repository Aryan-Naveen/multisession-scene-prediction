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
    models = {"last-seen": "last-seen", "histogram": "histogram", **reference_models(spec, days, 1.0)}
    out = {}
    for name, model in models.items():
        r = evaluate(model, days, scored_objects=movable, spec=spec)
        out[name] = {ph: pool_visits(r.summaries, r.evaluation_rows, ph) for ph in ("prior", "posterior")}
    return out


def test_oracle_is_a_ceiling_for_the_baselines(pooled):
    for phase in ("prior", "posterior"):
        for baseline in ("last-seen", "histogram"):
            assert pooled["knows-mood"][phase]["hit1"] > pooled[baseline][phase]["hit1"]


def test_realized_oracle_matches_closed_form(pooled):
    expected = expected_hit_rates(load_gridworld_spec(THREE), 1.0)["knows-mood"]
    assert abs(pooled["knows-mood"]["prior"]["hit1"] - expected["hit1"]) < 0.1


def test_mood_persistence_keeps_moods():
    spec = load_gridworld_spec(THREE)
    times = [480.0 + 10 * i for i in range(200)]

    def switches(s):
        moods = generate_gridworld_day(s, scene_id="x", visit_times=times, seed=1).moods
        return sum(a != b for a, b in zip(moods, moods[1:]))

    assert switches(dataclasses.replace(spec, mood_persistence=0.9)) < switches(spec) / 3
