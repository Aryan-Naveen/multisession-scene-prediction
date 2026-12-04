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
`evaluation_rows.json`). It shows two maps side by side. **Predicted** shows
each object's top-ranked prediction and **Actual** shows the true scene. Both
maps use the same fixed bounds and the same house layout, so you can compare
them directly.

```bash
uv run --extra viz streamlit run viewer/app.py -- \
  --run-dir runs/a-test-42 \
  --view-config viewer/configs/homer_plus.json
```

Both `--run-dir` and `--view-config` are required. There is no default run,
projection or house.

Above the maps:
- **Visit slider** and **Prior / Posterior** toggle. Visit 0 is the
  initialization visit. It is labelled `init` and has no scored predictions.
  **Jump to first scored visit** skips ahead to the first scored visit.
- **Hidden misses ≥ *threshold*** (shown when the config sets
  `miss_threshold`). The chip counts the objects hidden this visit whose saved
  top-1 error (`pred_xyz_error`) is at least the threshold. Click it to
  highlight them and draw their prediction → truth links. Every other object
  stays visible, muted. At visit 33 of `runs/a-test-42` it shows 12 in both
  phases.

On the maps:
- Color shows state, not identity. Objects are slate by default. Highlighted
  objects are orange, and everything else turns light grey while something is
  highlighted. Hover over an object for its name, confidence and error.
- On the Actual map, filled markers are observed objects and hollow markers
  are hidden ones. A half-tone marker is a group that mixes both.
- Objects at the same projected position merge into one badge with a count,
  placed at their exact shared coordinates. Hover lists every object in it.
- Rooms inspected this visit are shaded blue on both maps.

Below the maps:
- **Hidden only** and **Min top-1 error** filter both maps.
- **Links for all shown** adds faint links for every object.
- **Inspect object** highlights one object, numbers its ranked candidates,
  marks its true position and lists its candidates in a table.

### View config fields

| Field | Meaning |
| --- | --- |
| `name` | Optional label shown above the maps |
| `coordinate_indices` | Two indices into each saved xyz, as `[horizontal, vertical]` |
| `axis_labels` | Two axis titles |
| `units` | Unit string for the axes and errors, e.g. `"m"` or `"cells"` |
| `show_grid` | Draw cell-boundary grid lines. Cells are centred on multiples of `grid_step` |
| `grid_step` | Optional cell size, used when `show_grid` is true (default 1) |
| `reverse_vertical_axis` | Put the smallest vertical value at the top |
| `miss_threshold` | Optional. Error threshold for the hidden-miss chip, in `units`. The chip is hidden when this is unset |
| `scene_geometry` | Optional. Path, relative to the config, to a JSON file of rooms and furniture |
| `floor_plan` | Optional. A registered image: `{"image": path, "extent": [x0, x1, y0, y1], "opacity": 0.6}`, with `extent` in map units |

A `scene_geometry` file uses the run's xyz frame, so the config's projection
applies to it:

- **`rooms`**: each room has an `id` (matching `inspected_room_ids`), a
  `label`, and either an xyz `center` + `size` box or a `polygon` of map
  `[x, y]` points. Rooms are drawn as thin dotted outlines.
- **`furniture`**: each item has a `kind` (`couch`, `bed`, `table` or
  `counter`), xyz `center` and `size`, and an optional `back`
  (`+x`/`-x`/`+y`/`-y`/`+z`/`-z`) for which side the couch back or bed
  headboard faces. Each item is drawn as a muted top-down sprite from
  `viewer/assets/sprites/`, sized to its footprint in map units.

The maps label room outlines and furniture footprints as schematic. Solid
walls appear only when a registered `floor_plan` image is supplied.

Shipped configs:

- **`homer_plus.json`** plots X/Z in meters, with a 1 m miss threshold. It uses
  `viewer/assets/homer_env0_scene.json`, the axis-aligned bounding boxes of
  VirtualHome apartment 0's rooms and main furniture. That file comes from the
  sibling `homer-virtualhome` repo (`outputs/probe/env0/graph.json` plus
  `mappings/homer_env0.json`). HOMER+ room names map onto apartment rooms, so
  for example "dining room" is drawn as the apartment's kitchen.
- **`gridworld.json`** plots column/row in cells, with grid lines, row 0 at
  the top, a 1-cell miss threshold and no house assets. It expects positions
  exported as `(column, row, 0)` in the existing schema.
