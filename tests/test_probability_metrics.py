"""Probability metrics: marginal and joint NLL, factorized gain, observation-update gain."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from scene_bench.benchmark import evaluate, load_replay_days
from scene_bench.datasets.gridworld import load_gridworld_spec
from scene_bench.datasets.timeline import Object, SceneTimeline, Snapshot
from scene_bench.evaluation.metrics import GainTotals, LossTotals, pool_observation_gain, pool_visits, summarize_visits
from scene_bench.evaluation.records import LocationCandidate, ReplayDay, to_json
from scene_bench.evaluation.simulate import Simulation
from scene_bench.models.latent_map import GridworldAdapter, LatentMAPModel
from scene_bench.protocol.sessions import Session

SIMPLE = "configs/gridworld/one_mood_extremely_simple.json"
CELLS = {0: (0.0, 0.0, 0.0), 1: (1.0, 0.0, 0.0)}


# ---- toy models over two cells ----

class _Toy:
    """Two objects, each in cell 0 or 1 with probability 1/2. ``joint`` gives P(cell_a, cell_b)."""

    def __init__(self, joint):
        self.joint = joint
        self.log = []  # (event, visit index or None)

    def observe(self, session):
        self.log.append(("observe", None))

    def predict(self, context):
        return {o: (LocationCandidate(CELLS[0], 0.5), LocationCandidate(CELLS[1], 0.5)) for o in "ab"}

    def joint_log_prob(self, context, locations):
        self.log.append(("score", context.visit_index))
        cells = {o: next(c for c, xyz in CELLS.items() if xyz == p) for o, p in locations.items()}
        unknown = set(cells) - {"a", "b"}
        if unknown:
            raise KeyError(sorted(unknown))
        p = sum(self.joint[(a, b)] for a in (0, 1) for b in (0, 1)
                if cells.get("a", a) == a and cells.get("b", b) == b)
        return math.log(p) if p > 0 else -math.inf


INDEPENDENT = {(a, b): 0.25 for a in (0, 1) for b in (0, 1)}
CORRELATED = {(0, 0): 0.5, (1, 1): 0.5, (0, 1): 0.0, (1, 0): 0.0}


class _Unscored:
    def observe(self, session):
        pass

    def predict(self, context):
        return {}


def _days(placements, observed):
    """One day: an init visit seeing everything, then visits with (cell_a, cell_b) and the ids seen."""
    snaps, sessions = [], []
    for t, ((ca, cb), seen) in enumerate(zip([(0, 0), *placements], [("a", "b"), *observed])):
        objs = (Object("a", "a", CELLS[ca]), Object("b", "b", CELLS[cb]))
        snaps.append(Snapshot(float(t), objs))
        sessions.append(Session(float(t), ("room",), tuple(o for o in objs if o.id in seen)))
    timeline = SceneTimeline("toy", {o.id: o for o in snaps[0].objects}, tuple(snaps))
    return [ReplayDay("toy", 0, timeline, tuple(sessions))]


def _run(model, placements, observed):
    records, rows = Simulation(model, _days(placements, observed)).run()
    return records, rows, summarize_visits(records, rows)


# ---- latent model fixtures ----

@pytest.fixture(scope="module")
def simple():
    spec = load_gridworld_spec(SIMPLE)
    days = load_replay_days(dataset="gridworld", gridworld_config=SIMPLE, max_days=1)
    return spec, days


def _latent(spec, **kw):
    adapter = GridworldAdapter(grid=spec.grid, object_ids=[o.id for o in spec.objects])
    return LatentMAPModel(scene=adapter, **{"n_latent_samples": 32, "em_steps": 1, **kw})


# ---- tests ----

def test_singleton_joint_equals_marginal(simple):
    spec, days = simple
    _, rows = Simulation(_latent(spec), days, scored_objects=[o.id for o in spec.objects]).run()
    checked = 0
    for row in rows:
        if row.location_nll_status != "ok":
            continue
        mass = sum(c.confidence for c in row.predicted_locations if c.xyz == row.true_xyz)
        assert math.isclose(row.location_nll, -math.log(mass), rel_tol=1e-9, abs_tol=1e-12)
        checked += 1
    assert checked > 0


def test_one_latent_sample_is_independent(simple):
    """With one latent sample the objects are independent: joint = sum of marginals, gain 0."""
    spec, days = simple
    r = evaluate(_latent(spec, n_latent_samples=1), days, scored_objects=[o.id for o in spec.objects])
    for ph in ("prior", "posterior"):
        j = pool_visits(r.summaries, r.evaluation_rows, ph)["joint"]
        assert j["joint"]["examples"] > 0
        assert abs(j["gain"]["finite_mean"]) < 1e-9


def test_independent_toy_joint_is_sum_of_marginals():
    _, _, summaries = _run(_Toy(INDEPENDENT), [(0, 1)], [()])
    joint = summaries[0].prior.joint
    assert math.isclose(joint.joint.finite_sum, 2 * math.log(2))
    assert math.isclose(joint.factorized.finite_sum, joint.joint.finite_sum)
    assert joint.gain.finite_sum == pytest.approx(0)


def test_correlated_toy_same_marginals_different_joint():
    _, rows_i, ind = _run(_Toy(INDEPENDENT), [(1, 1)], [()])
    _, rows_c, cor = _run(_Toy(CORRELATED), [(1, 1)], [()])
    # Identical marginals...
    assert [r.location_nll for r in rows_i] == pytest.approx([r.location_nll for r in rows_c])
    # ...but the correlated joint gives the realized arrangement twice the probability.
    assert cor[0].prior.joint.joint.mean == pytest.approx(math.log(2) / 2)
    assert ind[0].prior.joint.joint.mean == pytest.approx(math.log(2))
    assert cor[0].prior.joint.gain.finite_mean == pytest.approx(math.log(2) / 2)


def test_zero_probability_is_infinite_not_dropped():
    records, rows, summaries = _run(_Toy(CORRELATED), [(0, 1), (1, 1)], [(), ()])
    first = summaries[0].prior.joint
    assert records[1].joint_scores["prior"].status == "infinite"
    assert first.joint.status == "infinite" and first.joint.mean == math.inf
    assert first.gain.negative_infinite == 1 and first.gain.finite_pairs == 0
    pooled = pool_visits(summaries, rows, "prior")
    assert pooled["joint"]["joint"]["status"] == "infinite"  # One infinite visit makes the pool infinite.
    assert pooled["joint"]["joint"]["infinite"] == 1 and pooled["joint"]["joint"]["examples"] == 2
    assert pooled["joint"]["gain"]["finite_pairs"] == 1  # The finite pair is kept; the other is counted.
    text = json.dumps(to_json(pooled), allow_nan=False)
    assert '"mean": "inf"' in text


def test_empty_hidden_subset_is_not_an_example():
    records, rows, summaries = _run(_Toy(INDEPENDENT), [(0, 1), (1, 0)], [("a", "b"), ()])
    assert records[1].joint_scores["prior"].status == "no_targets"
    assert summaries[0].prior.joint.joint.examples == 0
    pooled = pool_visits(summaries, rows, "posterior")["joint"]["joint"]
    assert pooled["examples"] == 1 and pooled["objects"] == 2  # Only the second visit counts.


def test_unsupported_scoring_is_reported():
    records, rows, summaries = _run(_Unscored(), [(0, 1)], [()])
    assert {r.location_nll_status for r in rows} == {"unsupported"}
    assert records[1].joint_scores["prior"].status == "unsupported"
    pooled = pool_visits(summaries, rows, "prior")
    assert pooled["nll"]["status"] == "unsupported" and pooled["nll"]["mean"] is None
    assert pool_observation_gain(summaries)["marginal_nll_reduction"]["unavailable"] == 2


def test_object_outside_catalog_does_not_shrink_the_subset():
    model = _Toy(INDEPENDENT)
    day = _days([(0, 1)], [()])[0]
    extra = Object("lamp", "lamp", CELLS[0])  # Not modeled by the toy.
    snap = day.timeline.snapshots[1]
    snaps = (day.timeline.snapshots[0], Snapshot(snap.time_minutes, (*snap.objects, extra)))
    timeline = SceneTimeline("toy", {**day.timeline.objects, "lamp": extra}, snaps)
    records, _ = Simulation(model, [ReplayDay("toy", 0, timeline, day.sessions)]).run()
    score = records[1].joint_scores["prior"]
    assert score.status == "unsupported" and score.object_ids == ("a", "b", "lamp")
    records, _ = Simulation(_Toy(INDEPENDENT), [ReplayDay("toy", 0, timeline, day.sessions)],
                            scored_objects=["a", "b"]).run()
    assert records[1].joint_scores["prior"].status == "ok"


def test_undefined_gain_is_not_zero():
    g = GainTotals.of(("infinite", None), ("infinite", None), 2) + GainTotals.of(("ok", 3.0), ("ok", 1.0), 2)
    assert g.undefined == 1 and g.finite_pairs == 1 and g.finite_mean == pytest.approx(1.0)
    only = GainTotals.of(("infinite", None), ("infinite", None), 2)
    assert only.finite_mean is None and only.undefined == 1
    assert LossTotals.of(("invalid", None)).status == "invalid"
    assert LossTotals().status == "no_targets"


def test_prior_scored_before_observe_posterior_after():
    model = _Toy(INDEPENDENT)
    _run(model, [(0, 1)], [("a",)])
    events = [e for e, _ in model.log]
    first_observe = events.index("observe")
    second_observe = events.index("observe", first_observe + 1)
    before = events[first_observe + 1:second_observe]
    after = events[second_observe + 1:]
    assert before and set(before) == {"score"} and after and set(after) == {"score"}


def test_latent_scoring_is_read_only_and_uses_the_cache(simple):
    spec, days = simple
    model = _latent(spec)
    sim = Simulation(model, days, scored_objects=[o.id for o in spec.objects])
    original = model.joint_log_prob
    seen = []

    def spy(context, locations):
        theta, history = model._theta.copy(), len(model._likelihood_history)
        cached = model._current_visit_index == context.visit_index
        out = original(context, locations)
        assert np.array_equal(theta, model._theta) and history == len(model._likelihood_history)
        seen.append((context.visit_index, history, cached))
        return out

    model.joint_log_prob = spy
    sim.run()
    # Prior queries come before the visit is added to the history; posterior ones read its cached posterior.
    assert any(not cached and history == visit for visit, history, cached in seen)
    assert any(cached and history == visit + 1 for visit, history, cached in seen)
    assert all(cached == (history == visit + 1) for visit, history, cached in seen)


def test_old_saved_run_still_renders(tmp_path):
    from scene_bench.experiment import load_saved_run, render_saved_run

    run = Path("runs/one_mood_extremely_simple-w0-s0")
    out = tmp_path / "viewer.html"
    render_saved_run(run, out)
    html = out.read_text()
    assert "marginal NLL" in html and "Infinity" not in html
    _, _, results, _, _ = load_saved_run(run)
    records, rows = results["histogram"]
    assert {r.location_nll_status for r in rows} == {"unsupported"} and not records[1].joint_scores
