"""HistogramModel: smoothed counts, positive and negative evidence, probability scoring."""

import math

import numpy as np
import pytest

from scene_bench.benchmark import _gridworld_adapter, evaluate, load_replay_days
from scene_bench.datasets.gridworld import load_gridworld_spec
from scene_bench.evaluation.metrics import pool_visits
from scene_bench.evaluation.records import VisitContext
from scene_bench.models.histogram import BinnedHistogramModel, HistogramModel
from scene_bench.protocol.sessions import Session

SIMPLE = "configs/gridworld/two_moods_simple.json"


@pytest.fixture(scope="module")
def setup():
    spec = load_gridworld_spec(SIMPLE)
    days = load_replay_days(dataset="gridworld", gridworld_config=SIMPLE, max_days=2)
    return spec, days


def _ctx(i):
    return VisitContext("d", i, 0.0, 0.0, {})


def _probs(model, i, object_id):
    """Marginal over every cell, from predict, in the adapter's cell order."""
    xyz = model._location_xyz
    out = np.zeros(len(xyz))
    for cand in model.predict(_ctx(i))[object_id]:
        out[int(np.flatnonzero((xyz == cand.xyz).all(axis=1))[0])] = cand.confidence
    return out


def test_negative_evidence_and_detections(setup):
    spec, days = setup
    adapter = _gridworld_adapter(spec)
    model = HistogramModel(scene=adapter, alpha=0.1)
    sessions = [s for d in days for s in d.sessions]
    model.observe(sessions[0])  # Full init visit.
    partial = next(s for s in sessions[1:] if s.visible_cells and len(s.observed_objects) < len(sessions[0].observed_objects))
    model.observe(partial)
    seen = {o.id: adapter.location_index(o.position_xyz) for o in partial.observed_objects if o.id in adapter.object_ids}
    visible = [adapter._cell_index[c] for c in partial.visible_cells]
    for object_id in adapter.object_ids:
        post = _probs(model, 1, object_id)
        assert post.sum() == pytest.approx(1.0)
        if object_id in seen:
            assert post[seen[object_id]] == pytest.approx(1.0)  # A detection fixes the location.
        else:
            assert np.all(post[visible] == 0)  # Searched cells are ruled out...
            prior = _probs(model, 2, object_id)
            assert np.all(prior[visible] > 0)  # ...for this visit only: the next prior is the counts again.


def test_joint_is_product_of_marginals(setup):
    spec, days = setup
    r = evaluate("histogram", days, scored_objects=[o.id for o in spec.objects], spec=spec)
    for phase in ("prior", "posterior"):
        j = pool_visits(r.summaries, r.evaluation_rows, phase)["joint"]
        assert j["joint"]["examples"] > 0 and j["joint"]["status"] == "ok"
        assert abs(j["gain"]["finite_mean"]) < 1e-9
    assert {row.location_nll_status for row in r.evaluation_rows} == {"ok"}


def test_prior_matches_smoothed_counts(setup):
    spec, days = setup
    adapter = _gridworld_adapter(spec)
    model = HistogramModel(scene=adapter, alpha=0.5)
    init = days[0].sessions[0]
    model.observe(init)
    obj = next(o for o in init.observed_objects if o.id in adapter.object_ids)
    k = len(adapter.location_xyz)
    expected = math.log((1 + 0.5) / (1 + 0.5 * k))
    assert model.joint_log_prob(_ctx(1), {obj.id: obj.position_xyz}) == pytest.approx(expected)
    with pytest.raises(KeyError):
        model.joint_log_prob(_ctx(1), {"bed": obj.position_xyz})


def test_raw_counts_give_zero_probability_elsewhere(setup):
    spec, days = setup
    adapter = _gridworld_adapter(spec)
    model = HistogramModel(scene=adapter, alpha=0.0)
    init = days[0].sessions[0]
    model.observe(init)
    obj = next(o for o in init.observed_objects if o.id in adapter.object_ids)
    other = next(tuple(x) for x in adapter.location_xyz if tuple(x) != obj.position_xyz)
    assert model.joint_log_prob(_ctx(1), {obj.id: other}) == -math.inf
    assert len(model.predict(_ctx(1))[obj.id]) == 1


def test_binned_histogram_uses_inspected_rooms():
    from scene_bench.datasets.timeline import Object

    model = BinnedHistogramModel()
    a0, b0 = Object("a", "a", (0.0, 0.0, 0.0), "kitchen"), Object("b", "b", (5.0, 0.0, 5.0), "bedroom")
    model.observe(Session(0.0, ("kitchen", "bedroom"), (a0, b0)))
    model.observe(Session(1.0, ("kitchen",), ()))  # The kitchen was searched: a is not there.
    assert model.predict(_ctx(1))["a"] == ()
    assert len(model.predict(_ctx(1))["b"]) == 1
    assert len(model.predict(_ctx(2))["a"]) == 1  # Next prior: the counts again.
    with pytest.raises(ValueError):
        model.observe(Session(2.0, ("kitchen",), (), visible_cells=((0, 0),)))
