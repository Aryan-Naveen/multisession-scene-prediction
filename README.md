# multisession-scene-prediction

Multi-session scene prediction research code.

## Layout

- `src/scene_bench/` — benchmark source code
  - `datasets/` — dataset loaders
- `configs/` — experiment configs
- `scripts/` — setup scripts (dataset download)

## Setup

Requires [uv](https://docs.astral.sh/uv/) and git.

```bash
uv sync                          # creates .venv with scene_bench installed (editable)
scripts/download_homer.sh        # HOMER+ routines into data/HOMER_PLUS (~2.7 GB)
scripts/download_homer.sh --full # or the whole dataset repo (~7.5 GB)
```

3D positions (`data/HOMER_PLUS_xyz/<household>/<split>/<day>/positions.json`)
come from staging each HOMER+ day in VirtualHome with the sibling
`homer-virtualhome` repo (`export_positions.py`, then copy `outputs/staged/*`).

The dataset is pinned to a fixed commit of
[Maithili/HOMER_PLUS](https://github.com/Maithili/HOMER_PLUS); `data/` is gitignored.

## Usage

```python
from scene_bench.datasets.homer import load_homer_day
timeline = load_homer_day("data/HOMER_PLUS/HouseholdA/routines_train/000.json")
```

Each snapshot lists every object (movable and fixed) with its xyz (meters,
VirtualHome world frame, y up) and HOMER+ room. Inspect which objects moved
between two times in a day:

```bash
uv run scene-bench inspect data/HOMER_PLUS/HouseholdA/routines_train/000.json 06:00 09:00
```

## Gridworld (synthetic, latent moods)

`configs/gridworld/three_moods.json` describes a 16×16 grid with four rooms
joined by doors, fixed furniture (bed, couch, dinner table), five movable
objects and three moods. Each mood gives every movable object a Gaussian
mixture over cells. At every visit a mood is drawn independently, then each
object is placed in a cell drawn from that mood's distribution. Models never
see the mood; it is kept in each replay day's `metadata["moods"]`.

Gridworld visits are cell trajectories (`src/scene_bench/protocol/trajectory.py`):
the robot walks between adjacent cells, through doors and around furniture, and
sees cells within `--sensor-radius` in its own room. Each visit sees the whole
grid with probability `full_visit_probability` and otherwise a uniform fraction
of it from `--min-coverage` (default 1/8, half a room) to 1. Sessions carry the
`trajectory` and `visible_cells`; HOMER+ stays room-level.

```bash
# End to end: generate days, run every baseline, write report + viewer.
uv run scene-bench experiment --config configs/gridworld/two_moods_simple.json --days 7
#   -> runs/two_moods_simple-w0-s0/{report.json, dataset.json, viewer.html, settings.json, config.json, <model>/}

# Or piecewise:
uv run scene-bench benchmark --dataset gridworld --model histogram --max-days 7 --world-seed 0
uv run scene-bench render-gridworld --days 3 --out outputs/gridworld.html

# Re-render a saved run with the current viewer (older runs show the new metrics as unavailable):
uv run scene-bench render-run runs/one_mood-w0-s0 --out outputs/one_mood.html
```

Specs, simplest first, all in the same house: `one_mood.json` (no latent: one
tight Gaussian per object), `two_moods_simple.json` (two moods, one Gaussian
each) and `three_moods.json` (three moods, 2–3 blobs per object). A spec's
optional `"mood_persistence": p` keeps the previous visit's mood with
probability p (default 0: a fresh draw every visit), so lower p means the scene
changes regime more often. The experiment scores movable objects only;
`scene-bench benchmark` also scores furniture.

The experiment also runs an oracle (`src/scene_bench/models/oracles.py`),
*knows-mood*: it is told each visit's true mood and guesses the most likely
cells under it, so no model can beat it on average. It appears in the table as
the `[knows-mood]` rows, in `report.json` (with its closed-form `expected`
Hit@K), and in the viewer as a dashed line and a grey column. The
viewer's chart is cumulative by default (pooled up to each visit); switch the
metric or to a trailing window (default 10 visits) or per-visit values above it.
Every point pools the underlying hits, errors and losses, never per-visit rates.

Probability metrics (`src/scene_bench/evaluation/metrics.py`) exist only for
models with `joint_log_prob` (gridworld `latent-map` and `histogram`); others read
`n/a`. On gridworld, `histogram` counts detections per cell with a Dirichlet
pseudocount (`alpha`, default 0.1) and, after a visit, rules out the cells it
searched; its objects are independent, so its joint gain is zero by design. All are
NLLs in nats per object of the model's own discrete cells, so they compare only
models with the same support:

- **marginal NLL**: `-log P(true cell)` per scored object.
- **joint NLL**: a visit's *hidden* objects (scored, not observed on it) scored
  together, once per visit and phase, divided by the hidden count; also over
  visits with at least two hidden objects. Visits with nothing hidden are skipped.
- **joint gain**: the sum of the same model's marginal NLLs on that subset minus
  its joint NLL. Positive means modelling the arrangement helped; read it with
  the joint NLL itself.
- **observation-update gain**: posterior minus prior on exactly the same hidden
  objects (Hit@1/3/5 change, marginal and joint NLL reduction). It combines
  negative search evidence and cross-object inference.

A zero probability is an infinite NLL: it is counted and makes a pooled mean
`inf` (saved as the string `"inf"`), never dropped. Gains average finite pairs
only and count the rest (+∞, −∞, undefined ∞ − ∞, unavailable).

The rendered page is a player: drag the slider, click a tick, or use ←/→ and
space to step or play through the visits. The **Predictions** tab overlays each
model's guesses for the objects a visit did not see (or, before the visit, for
every object), with movement precision/recall/F1 and Hit@K per visit, pooled
over the replay, and charted over time; furniture is not scored. The
**Episode** tab shows the hidden mood, coverage, the mood distributions and
where objects moved. The hash `#N/model/phase/tab`, e.g.
`gridworld.html#5/histogram/prior/pred`, opens and tracks a view. `--models`
picks the models (default: all), `--hit-radius` the Hit@K radius (default 1 m;
0.25 scores the exact cell).

Models: `last-seen` predicts each object where it was last seen; `histogram`
(from `feat/visualization`) counts each object's observed positions and ranks
them by frequency. Both implement `observe(session)` and `predict(context)`.

`--seed` drives the visit plans and trajectories, `--world-seed` the moods and
placements. To try another placement model, implement `PlacementDistribution`
in `src/scene_bench/datasets/gridworld.py` and register it in `PLACEMENT_TYPES`.
