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

## Scene viewer

A Streamlit + Plotly viewer for a saved run (`visit_records.json` +
`evaluation_rows.json`). The left map shows every object's top-ranked
prediction and the right map shows the actual scene. On the right, filled
markers are observed objects and hollow markers are hidden ones. Use the
slider to move through visits and switch between Prior and Posterior.

```bash
uv run --extra viz streamlit run viewer/app.py -- \
  --run-dir runs/a-test-42 \
  --view-config viewer/configs/homer_plus.json
```

Both `--run-dir` and `--view-config` are required. There is no default run or
projection.

Controls:
- **Hidden only** and **Min top-1 error** (the saved `pred_xyz_error`, in the
  config's units) filter both maps. A minimum of 0 turns the error filter off.
- **Prediction → actual links** draws lines from each top prediction to the
  true position.
- **Inspect object** shows the ranked candidates for one object, plus its
  actual position. Other objects stay on the maps, dimmed.

View configs (`viewer/configs/*.json`) control the 2D projection:

| Field | Meaning |
| --- | --- |
| `name` | Optional label shown above the maps |
| `coordinate_indices` | Two indices into each saved xyz, as `[horizontal, vertical]` |
| `axis_labels` | Two axis titles |
| `units` | Unit string for the axes and errors, e.g. `"m"` or `"cells"` |
| `show_grid` | Draw cell-boundary grid lines. Cells are centred on multiples of `grid_step` |
| `grid_step` | Optional cell size, used when `show_grid` is true (default 1) |
| `reverse_vertical_axis` | Put the smallest vertical value at the top |

`homer_plus.json` plots X/Z in meters. `gridworld.json` plots column/row in
cells, with grid lines and row 0 at the top. It expects positions exported as
`(column, row, 0)` in the existing schema.
