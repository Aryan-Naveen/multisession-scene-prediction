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
uv run scene-bench benchmark --dataset gridworld --max-days 7 --world-seed 0
uv run scene-bench render-gridworld --days 3 --out outputs/gridworld.html
```

The rendered page is a player: drag the slider, click a tick, or use ←/→ and
space to step or play through the visits; `gridworld.html#5` opens visit 5.

`--seed` drives the visit plans and trajectories, `--world-seed` the moods and
placements. To try another placement model, implement `PlacementDistribution`
in `src/scene_bench/datasets/gridworld.py` and register it in `PLACEMENT_TYPES`.
