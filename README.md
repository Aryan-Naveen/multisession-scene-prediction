# multisession-scene-prediction

Multi-session scene prediction research code.

## Layout

- `src/scene_bench/` — benchmark source code
  - `datasets/` — dataset loaders
- `configs/` — experiment configs (`homer_b_curated.json`: curated visit schedule)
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

## Benchmark

Replay a household's days through a model and score it. By default each day gets
the room-based schedule from `generate_visit_plan`:

```bash
uv run scene-bench benchmark --household A --seed 42 --output runs/a-test-42
```

The run directory holds `visit_records.json`, `evaluation_rows.json` and
`summaries.json`.

### Curated visit schedule (opt-in)

`--schedule-config PATH` switches to the curated planner. The config names its
own dataset, household and split, so `--household` and `--split` may only
repeat it. `--seed` is ignored because the config sets `seed` and `route_seed`.

```bash
uv run scene-bench benchmark --schedule-config configs/homer_b_curated.json \
    --model last-seen --output runs/b-test-curated
```

`configs/homer_b_curated.json` targets HOMER+ Household B (test split) and six
focus objects: 1034 chessboard, 1162 pen, 1059 cutting board, 1026 bowl,
1116 fork and 1176 remote control.

- **Initialization.** The first visit on the first day (`init_time`, 06:00) is
  an unscored full map. It is built directly from the snapshot, so it includes
  every present object, even one without a room.
- **Candidate starts.** Every `candidate_step_minutes` (5) from `earliest_start`
  to `latest_start`. A start is eligible if every snapshot in the next
  `stability_window_minutes` (15) matches the layout at the start within
  `xyz_tolerance` (0.05 m), for all objects. Snapshots inside the window are
  checked as well as the endpoints, so a move-and-return fails.
- **Away count.** Each candidate is classed as 0, 1 or 2+ focus objects away from
  home. "Away" compares the object's HOMER+ support/container and room with its
  placement at `home_time` (06:00) that day (`load_homer_placements` in
  `datasets/homer.py`). CLOSE edges and redundant ancestor edges are ignored, and
  ON versus INSIDE the same furnishing count as the same placement. This
  diagnostic is separate from the moved-since-last-seen movement metric.
- **Selection.** A seeded annealing search (`seed`, `search_iterations`) picks
  visits across all days toward `target_scored_visits` (40) and `bucket_targets`
  (`0`: 10, `1`: 6, `2+`: 24). Starts on the same day, including the
  initialization, are never less than `min_gap_minutes` (90) apart. Gaps near
  `preferred_gap_minutes` (120) are preferred. The counts are targets: any
  shortfall is reported, not hidden. The schedule is chronological and does not
  depend on the model.
- **Routes.** `patches` are named axis-aligned boxes (`min_xyz`/`max_xyz`) in
  the staged XYZ frame (meters, y up). `routes` are small named sets of patch
  ids. After the times are fixed, a separate RNG (`route_seed`) draws one route
  per scored visit. A visit observes exactly the objects inside its patches. A
  searched patch may be empty, and the rest of that patch's room stays
  unobserved. Every model on the same plan sees the same routes and observations.
- **What the model sees.** `observe()` gets a `Session` with only its coverage
  (`inspected_room_ids`, which is empty on patch visits, plus
  `inspected_patches` ids and bounds) and the objects actually observed.

A curated run adds `schedule.json` next to the usual files. It holds the config,
then each visit's arrival time, route and patch ids. Scored visits also get the
away count and bucket, the away objects (home and current placement, seen or
hidden), and a diagnostic group:

| Group | Meaning |
| --- | --- |
| `settled` | no focus object away |
| `all_seen` | every away object was observed |
| `mixed` | one away object was observed while another stayed hidden |
| `all_missed` | every away object stayed hidden |

`schedule.json` also has a summary: targets versus achieved per bucket,
shortfall, eligible starts per bucket, the same-day gap distribution and the
group counts. The CLI prints the same summary after the metrics table. All of
this ground truth stays on the evaluator and viewer side.

## Scene viewer

A Streamlit + Plotly viewer for a saved run. Both `--run-dir` and
`--view-config` are required.

```bash
# Curated Household B run
uv run --extra viz streamlit run viewer/app.py -- \
  --run-dir runs/b-test-curated \
  --view-config viewer/configs/homer_plus_household_b.json

# Older room-based run
uv run --extra viz streamlit run viewer/app.py -- \
  --run-dir runs/a-test-42 \
  --view-config viewer/configs/homer_plus.json
```

**Top row.** The visit scrubber sits next to the **Before looking / After
looking** control, which picks the prediction phase. Visit 0 is the unscored
initialization. The visit header gives day and time, plus one coverage summary,
for example "Desk and kitchen counter searched · 2 of 6 objects seen". With a
focus list, the count is over the focus objects; otherwise it is over all
objects.

**Shortcuts.** **Settled**, **Seen + hidden** and **All missed** jump to the
next visit in that group. They wrap around, and each button shows its count.
They only move the scrubber: the replay stays chronological. Curated runs take
their groups from `schedule.json`. Older runs fall back to the tracked objects
(the focus list, or else every object) that moved more than the benchmark's move
threshold since they were last seen.

### Scene tab

- **Two maps.** **Predicted** and **Actual** are the same size and share
  extents and house layout. Furniture is muted. The only accent color marks the
  searched patches, or the inspected rooms for exports without patch data.
- **Markers.** Focus objects get small labelled markers. On **Actual**, filled
  means seen this visit and hollow means hidden. **Actual** does not change when
  you switch phase. On **Predicted**, a marker is the top-1 prediction, crossed
  (⊗) when it is more than `miss_threshold` from the truth. Correct and
  stationary objects stay visible.
- **Show all objects** adds every other object as a small grey dot and lists it
  in the inspector. Configs without `focus_objects` always show every object.
- **Object inspector.** Pick an object below the maps or click its marker. It is
  ringed on both maps, and its lower-ranked candidates appear faintly on
  Predicted. The inspector shows when it was last seen, whether it was observed
  this visit, the top-1 error for the current phase and the ranked candidates.
  For curated runs, it also shows the home and current placement. The selection
  stays fixed while you scrub.

### Metrics tab

The Metrics tab follows the shared phase control. Curated runs first show the
quota summary and how many visits fall in each diagnostic group. Then come
three aligned charts of `summaries.json`, plotted as saved:

1. **Movement detection:** precision (dashed), recall (dotted) and F1 (solid).
2. **XYZ error:** median top-1 error, for all objects or movers.
3. **Accuracy@K:** share of objects with a top-K candidate within the hit radius
   (`hit_at_k`), with K read from the export.

All three use the same color and percentage or unit axes. An undefined value
(an empty denominator) breaks the line and gets a muted tick, never a fake zero.
A series undefined across the whole run is explained in its legend. Click a line
to open that visit. If `summaries.json` is missing, the Scene tab still works.

### View config fields

| Field | Meaning |
| --- | --- |
| `name` | Optional name for the config |
| `coordinate_indices` | Two indices into each saved xyz, as `[horizontal, vertical]` |
| `axis_labels` | Two axis titles |
| `units` | Unit string for the axes and errors, e.g. `"m"` or `"cells"` |
| `show_grid` | Draw cell-boundary grid lines. Cells are centred on multiples of `grid_step` |
| `grid_step` | Optional cell size, used when `show_grid` is true (default 1) |
| `reverse_vertical_axis` | Put the smallest vertical value at the top |
| `miss_threshold` | Optional. Top-1 error, in `units`, above which a Predicted marker is crossed out |
| `focus_objects` | Optional. `{object id: short label}` for the objects drawn with labels and counted in the coverage summary |
| `scene_geometry` | Optional. Path, relative to the config, to a JSON file of rooms and furniture |
| `floor_plan` | Optional. A registered image: `{"image": path, "extent": [x0, x1, y0, y1], "opacity": 0.6}`, with `extent` in map units |

A `scene_geometry` file uses the run's xyz frame, so the config's projection
applies to it:

- **`rooms`**: each room has an `id` (matching `inspected_room_ids`), a
  `label`, and either an xyz `center` + `size` box or a `polygon` of map
  `[x, y]` points. Rooms are drawn as thin dotted outlines.
  Without rooms, furniture or a floor plan, the maps draw a plain grid.
- **`furniture`**: each item has a `kind` (`couch`, `bed`, `table` or
  `counter`), xyz `center` and `size`, and an optional `back`
  (`+x`/`-x`/`+y`/`-y`/`+z`/`-z`) for which side the couch back or bed
  headboard faces. Each item is drawn as a muted top-down sprite from
  `viewer/assets/sprites/`, sized to its footprint in map units.

Room outlines and furniture footprints are schematic bounding boxes. Solid
walls appear only when a registered `floor_plan` image is supplied.

Searched patches need no geometry: their boxes are saved in each visit's
`observation.inspected_patches`.

Shipped configs:

- **`homer_plus_household_b.json`** is `homer_plus.json` plus the six Household B
  focus objects (chess, pen, board, bowl, fork, remote).
- **`homer_plus.json`** plots X/Z in meters, with a 1 m miss threshold and no
  focus list. It uses
  `viewer/assets/homer_env0_scene.json`, the axis-aligned bounding boxes of
  VirtualHome apartment 0's rooms and main furniture. That file comes from the
  sibling `homer-virtualhome` repo (`outputs/probe/env0/graph.json` plus
  `mappings/homer_env0.json`). HOMER+ room names map onto apartment rooms, so
  for example "dining room" is drawn as the apartment's kitchen.
- **`gridworld.json`** plots column/row in cells, with grid lines, row 0 at
  the top, a 1-cell miss threshold, and no focus list or house assets. It
  expects positions exported as `(column, row, 0)` in the existing schema.
