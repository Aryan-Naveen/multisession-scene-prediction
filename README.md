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

A **visit slider** above two tabs, **Scene** and **Metrics**, drives both of
them. Visit 0 is the initialization visit. It is labelled `init` and has no
scored predictions. **Jump to first scored visit** skips ahead to the first
scored visit.

### Scene tab

Above the maps:
- **Prior / Posterior** toggle.
- **Hidden misses ≥ *threshold*** (shown when the config sets
  `miss_threshold`). The chip counts the objects hidden this visit whose saved
  top-1 error (`pred_xyz_error`) is at least the threshold, in the config's
  units. Click it to highlight them and open the miss list beside the maps.
  Every other object stays visible, muted. At visit 33 of `runs/a-test-42`
  it shows 12 in both phases.

Beside the maps, while the chip is on:
- **Hidden misses list.** It shows each miss with its top-1 error and how long
  ago it was last seen, from the visit's `before.last_seen`. Misses are sorted
  by error, largest first.
- **Selecting a row.** Click a row to select that object. Its predicted and
  actual positions get a ring and a named callout, and its ranked candidates
  are numbered on the Predicted map. Click the row again to clear it. The
  list stays in sync with **Inspect object** below the maps.

Each map has one job:
- **Predicted** shows every object's top-1 prediction. Each highlighted object
  gets a line from its prediction to its true position, which is drawn as a
  hollow endpoint.
- **Actual** shows true placements. Filled markers are observed objects,
  hollow markers are hidden ones, and half-tone markers are mixed groups. The
  same objects are highlighted here, but error lines appear only on the
  Predicted map.

Both maps share fixed bounds, equal scale and the same house layout:
- Color shows state, not identity. Objects are slate by default. Highlighted
  objects are orange, and everything else turns light grey while something is
  highlighted. Hover over an object for its name, confidence and error.
- Objects at the same projected position merge into one badge, placed at their
  exact shared coordinates. The badge shows the count, or `k/n` when only `k`
  of its `n` objects are highlighted, so a stack with one miss doesn't look
  like seven. Hover lists every object in it.
- Rooms inspected this visit are shaded blue. Each room label sits in the
  inside corner with the fewest markers across the run, so labels stay put
  while you scrub.

Below the maps:
- **Hidden only** and **Min top-1 error** filter both maps.
- **Links for all shown** adds faint prediction → truth links for every object
  on the Predicted map.
- **Inspect object** picks any shown object, the same way as clicking a list
  row, and lists its ranked candidates in a table.

### Metrics tab

Three stacked charts of the per-visit summaries in `<run-dir>/summaries.json`,
all on the global visit index. They plot the values exactly as saved, without
recomputing or smoothing them:

1. **Movement detection**: precision, recall and F1 of predicted moves.
2. **Median top-1 XYZ error**, in the config's units. You can switch between
   All objects and Movers.
3. **Hit@K**: the share of objects with a candidate within the hit radius
   among the top K. You can switch between All objects and Movers. The K
   choices are read from the saved `hit_at_k` keys.

How the charts work:
- **Phase:** one shared **Prior / Posterior** control drives all three charts.
- **Color shows the model.** Last Seen is slate. Muted teal and rust are
  reserved for baselines added later. The run export doesn't name its model,
  so the label comes from the benchmark's model registry, which currently has
  only `last-seen`.
- **Line style shows the metric** in the movement chart: precision dashed,
  recall dotted, F1 solid and slightly heavier.
- **Alignment:** all three charts share the x-range and fixed margins, so a
  visit sits at the same horizontal position in each. Only the bottom chart
  shows the visit axis and day labels. Faint vertical lines mark day
  boundaries.
- **Markers:** per-visit markers are not drawn. The selected visit gets a thin
  neutral line and a marker on each series. Rates use percentage axes. Error
  uses the run's distance units.
- **Undefined vs. zero:** an undefined value (an empty denominator, such as
  precision with no predicted moves) breaks the line and gets a small muted
  tick below the plot. Hover the tick for the reason. A zero is drawn on the
  0% line: as a segment, or as a small dot when both neighbouring visits are
  undefined. A series that is undefined throughout the run is explained in the
  legend, for example "Precision — no predicted moves". The other series stay
  visible.
- **Hover:** shows the day, visit, value and the number of objects scored.
  Movement metrics show tp/fp/fn counts instead.
- **Clicking:** click a line to select that visit, then **Open visit N in
  Scene** to view it.
- **Definitions:** metric definitions, thresholds and scoring rules (for
  example, posterior is scored only on objects not observed that visit) are in
  the collapsible **Metric definitions and thresholds** section.

The run does not record the hit radius or move threshold. The tab shows the
defaults of the benchmark's `summarize_visits`, read from the installed
package: 1 m and 0.1 m. `run_benchmark` never overrides the hit radius. The
move threshold changes only through `scene-bench --move-threshold`. If
`summaries.json` is missing or malformed, the Metrics tab shows a message and
the Scene tab keeps working.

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
