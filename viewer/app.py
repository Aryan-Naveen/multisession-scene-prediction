"""Scene viewer for a saved benchmark run.

Launch:
    uv run --extra viz streamlit run viewer/app.py -- \
        --run-dir runs/b-test-curated \
        --view-config viewer/configs/homer_plus_household_b.json

Two equal maps, Predicted and Actual, share fixed extents and the same house layout.
Searched patches (or, for older runs, inspected rooms) get the one accent color. An
object inspector below the maps explains a single selected object. Curated runs add
``schedule.json`` with ground-truth diagnostics; older runs open without it.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

LAUNCH_EXAMPLE = (
    "uv run --extra viz streamlit run viewer/app.py -- \\\n"
    "    --run-dir runs/b-test-curated \\\n"
    "    --view-config viewer/configs/homer_plus_household_b.json"
)
SPRITE_DIR = Path(__file__).parent / "assets" / "sprites"
SPRITE_KINDS = ("couch", "bed", "table", "counter")
MAP_HEIGHT = 600
PHASES = ("prior", "posterior")
PHASE_LABELS = {"prior": "Before looking", "posterior": "After looking"}

INK = "#1f2328"
INK_SOFT = "#5f6773"
OBJECT = "#2f3742"  # focus objects (or every object without a focus list)
OTHER = "#b3bac3"  # non-focus objects under "Show all objects"
ACCENT = "#d9480f"  # searched patches / inspected rooms: the only accent on the maps
ROOM_LINE = "rgba(110,118,130,0.45)"
ROOM_FILL = "rgba(120,130,145,0.03)"
FURNITURE_OPACITY = 0.45


def tint(hex_color: str, alpha: float) -> str:
    r, g, b = (int(hex_color[i : i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #


def fail(message: str) -> None:
    st.error(message)
    st.code(LAUNCH_EXAMPLE, language="bash")
    st.stop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--run-dir")
    parser.add_argument("--view-config")
    args, _ = parser.parse_known_args(sys.argv[1:])
    missing = [flag for flag, value in (("--run-dir", args.run_dir), ("--view-config", args.view_config)) if not value]
    if missing:
        fail(f"Missing required argument(s): {', '.join(missing)}. Pass them after `--` on the streamlit command line.")
    return args


@dataclass(frozen=True)
class Room:
    id: str
    label: str
    polygon: tuple[tuple[float, float], ...]  # map coordinates


@dataclass(frozen=True)
class Furniture:
    kind: str
    label: str
    center: tuple[float, float]
    size: tuple[float, float]
    rotation: int  # degrees clockwise applied to the sprite (back starts at the top edge)


@dataclass(frozen=True)
class FloorPlan:
    source: str  # data URI
    extent: tuple[float, float, float, float]  # x0, x1, y0, y1 in map coordinates
    opacity: float


@dataclass(frozen=True)
class ViewConfig:
    name: str
    indices: tuple[int, int]
    axis_labels: tuple[str, str]
    units: str
    show_grid: bool
    grid_step: float
    reverse_vertical_axis: bool
    miss_threshold: float | None
    focus: dict[str, str] = field(default_factory=dict)  # object id -> short label, in display order
    rooms: tuple[Room, ...] = ()
    furniture: tuple[Furniture, ...] = ()
    floor_plan: FloorPlan | None = None

    @property
    def has_geometry(self) -> bool:
        return bool(self.rooms or self.furniture or self.floor_plan)


def is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def is_vec(value, n: int) -> bool:
    return isinstance(value, list) and len(value) == n and all(is_number(v) for v in value)


def data_uri(path: Path) -> str:
    mime = {".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}.get(
        path.suffix.lower()
    )
    if mime is None:
        raise ValueError(f"unsupported image type `{path.suffix}` (use .svg, .png or .jpg)")
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


def sprite_side(back: str, indices: tuple[int, int], reverse_vertical: bool) -> str | None:
    """Which screen edge a world-axis direction such as '-x' points to on the map."""
    axis = "xyz".index(back[1])
    positive = back[0] == "+"
    if axis == indices[0]:
        return "right" if positive else "left"
    if axis == indices[1]:
        return "top" if positive != reverse_vertical else "bottom"
    return None


def load_scene_geometry(path: Path, indices, reverse_vertical, problems: list[str]):
    """Rooms and furniture from a scene-geometry JSON (positions in the run's xyz frame)."""
    try:
        raw = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        problems.append(f"`scene_geometry` could not be read: {exc}")
        return (), ()

    h, v = indices
    rooms = []
    for i, room in enumerate(raw.get("rooms", [])):
        if not isinstance(room.get("id"), str):
            problems.append(f"room {i}: `id` must be the room id used in inspected_room_ids")
            continue
        label = room.get("label", room["id"].replace("_", " "))
        if is_vec(room.get("center"), 3) and is_vec(room.get("size"), 3):
            c, s = room["center"], room["size"]
            x0, x1 = c[h] - s[h] / 2, c[h] + s[h] / 2
            y0, y1 = c[v] - s[v] / 2, c[v] + s[v] / 2
            polygon = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
        elif isinstance(room.get("polygon"), list) and len(room["polygon"]) >= 3 and all(
            is_vec(p, 2) for p in room["polygon"]
        ):
            polygon = tuple((float(p[0]), float(p[1])) for p in room["polygon"])
        else:
            problems.append(f"room `{room['id']}`: give `center`+`size` (xyz) or `polygon` (map [x, y] points)")
            continue
        rooms.append(Room(id=room["id"], label=label, polygon=polygon))

    furniture = []
    for i, item in enumerate(raw.get("furniture", [])):
        kind = item.get("kind")
        if kind not in SPRITE_KINDS or not (is_vec(item.get("center"), 3) and is_vec(item.get("size"), 3)):
            problems.append(f"furniture {i}: needs `kind` in {list(SPRITE_KINDS)} and xyz `center` and `size`")
            continue
        back = item.get("back")
        if back is not None and back not in ("+x", "-x", "+y", "-y", "+z", "-z"):
            problems.append(f"furniture {i}: `back` must be one of +x, -x, +y, -y, +z, -z")
            continue
        side = sprite_side(back, indices, reverse_vertical) if back else None
        c, s = item["center"], item["size"]
        furniture.append(Furniture(
            kind=kind, label=item.get("label", kind),
            center=(float(c[h]), float(c[v])), size=(float(s[h]), float(s[v])),
            rotation={None: 0, "top": 0, "right": 90, "bottom": 180, "left": 270}[side],
        ))
    return tuple(rooms), tuple(furniture)


def load_view_config(path: Path) -> ViewConfig:
    if not path.is_file():
        fail(f"View config not found: `{path}`")
    try:
        raw = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        fail(f"View config `{path}` is not valid JSON: {exc}")

    problems = []
    indices = raw.get("coordinate_indices")
    if not (isinstance(indices, list) and len(indices) == 2 and all(isinstance(i, int) and 0 <= i <= 2 for i in indices)):
        problems.append("`coordinate_indices` must be two integers in 0–2, e.g. [0, 2]")
    labels = raw.get("axis_labels")
    if not (isinstance(labels, list) and len(labels) == 2 and all(isinstance(s, str) for s in labels)):
        problems.append('`axis_labels` must be two strings, e.g. ["X", "Z"]')
    if not isinstance(raw.get("units"), str):
        problems.append('`units` must be a string, e.g. "m"')
    for key in ("show_grid", "reverse_vertical_axis"):
        if not isinstance(raw.get(key), bool):
            problems.append(f"`{key}` must be true or false")
    grid_step = raw.get("grid_step", 1)
    if not (is_number(grid_step) and grid_step > 0):
        problems.append("`grid_step` must be a positive number")
    miss_threshold = raw.get("miss_threshold")
    if miss_threshold is not None and not (is_number(miss_threshold) and miss_threshold > 0):
        problems.append("`miss_threshold` must be a positive number in the config's `units`")
    focus = raw.get("focus_objects", {})
    if not (isinstance(focus, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in focus.items())):
        problems.append('`focus_objects` must map object ids to short labels, e.g. {"1026": "bowl"}')
        focus = {}
    if problems:
        fail(f"Invalid view config `{path}`:\n\n" + "\n".join(f"- {p}" for p in problems))

    base = path.parent
    reverse = raw["reverse_vertical_axis"]
    rooms, furniture, floor_plan = (), (), None
    if raw.get("scene_geometry") is not None:
        geometry_path = base / raw["scene_geometry"]
        if not geometry_path.is_file():
            problems.append(f"`scene_geometry` file not found: `{geometry_path}`")
        else:
            rooms, furniture = load_scene_geometry(geometry_path, tuple(indices), reverse, problems)
    if raw.get("floor_plan") is not None:
        plan = raw["floor_plan"]
        if not (isinstance(plan, dict) and isinstance(plan.get("image"), str) and is_vec(plan.get("extent"), 4)):
            problems.append("`floor_plan` needs `image` (path) and `extent` [x0, x1, y0, y1] in map units")
        else:
            try:
                floor_plan = FloorPlan(
                    source=data_uri(base / plan["image"]),
                    extent=tuple(float(e) for e in plan["extent"]),
                    opacity=float(plan.get("opacity", 0.6)),
                )
            except (OSError, ValueError) as exc:
                problems.append(f"`floor_plan.image` could not be loaded: {exc}")
    if problems:
        fail(f"Invalid view config `{path}`:\n\n" + "\n".join(f"- {p}" for p in problems))

    return ViewConfig(
        name=raw.get("name", path.stem),
        indices=(indices[0], indices[1]),
        axis_labels=(labels[0], labels[1]),
        units=raw["units"],
        show_grid=raw["show_grid"],
        grid_step=float(grid_step),
        reverse_vertical_axis=reverse,
        miss_threshold=float(miss_threshold) if miss_threshold is not None else None,
        focus=dict(focus),
        rooms=rooms,
        furniture=furniture,
        floor_plan=floor_plan,
    )


@st.cache_data(show_spinner="Loading run…")
def load_run(run_dir: str) -> tuple[list[dict], list[dict]]:
    root = Path(run_dir)
    loaded = []
    for name in ("visit_records.json", "evaluation_rows.json"):
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(str(path))
        loaded.append(json.loads(path.read_text()))
    return loaded[0], loaded[1]


@st.cache_data(show_spinner=False)
def load_schedule(run_dir: str) -> dict | None:
    """Curated-run metadata (`schedule.json`), or None for runs without it."""
    path = Path(run_dir) / "schedule.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("visits"), list) or "summary" not in data:
        return None
    return data


@st.cache_data
def sprite_uri(kind: str, rotation: int) -> str:
    svg = (SPRITE_DIR / f"{kind}.svg").read_text()
    if rotation:
        head_end = svg.index(">", svg.index("<svg")) + 1
        svg = f'{svg[:head_end]}<g transform="rotate({rotation} 50 50)">{svg[head_end:].replace("</svg>", "</g></svg>")}'
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


# --------------------------------------------------------------------------- #
# Run model
# --------------------------------------------------------------------------- #


def object_sort_key(object_id: str):
    return (0, int(object_id), "") if object_id.isdigit() else (1, 0, object_id)


@dataclass
class Run:
    visits: dict[int, dict]  # visit_index -> visit record
    rows: dict[tuple[int, str], dict[str, dict]]  # (visit_index, phase) -> object_id -> row
    labels: dict[str, str]  # object_id -> dataset label
    day_order: list[str]
    scored_visits: list[int]
    schedule: dict | None  # schedule.json, curated runs only
    has_patches: bool  # the export records searched patches


def build_run(visit_records: list[dict], evaluation_rows: list[dict], schedule: dict | None) -> Run:
    visits = {record["before"]["visit_index"]: record for record in visit_records}
    rows: dict[tuple[int, str], dict[str, dict]] = defaultdict(dict)
    for row in evaluation_rows:
        rows[(row["visit_index"], row["phase"])][row["object_id"]] = row

    labels: dict[str, str] = {}
    for record in visit_records:
        for context in (record["before"], record["after"]):
            for object_id, seen in context["last_seen"].items():
                labels[object_id] = seen["object"]["label"]
        for obj in record["observation"]["observed_objects"]:
            labels[obj["id"]] = obj["label"]

    day_order: list[str] = []
    for index in sorted(visits):
        day_id = visits[index]["before"]["day_id"]
        if day_id not in day_order:
            day_order.append(day_id)

    scored = sorted({visit for visit, _ in rows if visit in visits})
    has_patches = any("inspected_patches" in r["observation"] for r in visit_records)
    return Run(visits, dict(rows), labels, day_order, scored, schedule, has_patches)


def project(xyz, view: ViewConfig) -> tuple[float, float]:
    return float(xyz[view.indices[0]]), float(xyz[view.indices[1]])


def patch_rect(patch: dict, view: ViewConfig) -> tuple[float, float, float, float]:
    (x0, y0), (x1, y1) = project(patch["min_xyz"], view), project(patch["max_xyz"], view)
    return min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)


def axis_bounds(visit_records: list[dict], evaluation_rows: list[dict], view: ViewConfig):
    """Fixed bounds covering every position, patch and the house geometry, shared by both maps."""
    points = []
    for row in evaluation_rows:
        points.append(project(row["true_xyz"], view))
        points.extend(project(c["xyz"], view) for c in row["predicted_locations"])
    for record in visit_records:
        points.extend(project(o["position_xyz"], view) for o in record["observation"]["observed_objects"])
        for patch in record["observation"].get("inspected_patches", []):
            x0, x1, y0, y1 = patch_rect(patch, view)
            points += [(x0, y0), (x1, y1)]
    for room in view.rooms:
        points.extend(room.polygon)
    for item in view.furniture:
        (cx, cy), (w, h) = item.center, item.size
        points += [(cx - w / 2, cy - h / 2), (cx + w / 2, cy + h / 2)]
    if view.floor_plan:
        x0, x1, y0, y1 = view.floor_plan.extent
        points += [(x0, y0), (x1, y1)]
    if not points:
        return (-1.0, 1.0), (-1.0, 1.0)

    bounds = []
    for axis in (0, 1):
        lo = min(p[axis] for p in points)
        hi = max(p[axis] for p in points)
        if view.show_grid:
            step = view.grid_step  # cells are centred on multiples of grid_step
            lo = math.floor(lo / step) * step - step / 2
            hi = math.ceil(hi / step) * step + step / 2
        else:
            pad = max(0.04 * (hi - lo), 0.4)
            lo, hi = lo - pad, hi + pad
        bounds.append((lo, hi))
    return bounds[0], bounds[1]


# --------------------------------------------------------------------------- #
# Formatting
# --------------------------------------------------------------------------- #


def fmt_clock(minutes: float) -> str:
    minutes = int(round(minutes)) % (24 * 60)
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def fmt_error(value, units: str) -> str:
    return "n/a" if value is None else f"{value:.2f} {units}"


def fmt_since(minutes: float) -> str:
    total = max(int(round(minutes)), 0)
    if total < 60:
        return f"{total}m"
    hours, mins = divmod(total, 60)
    if hours < 24:
        return f"{hours}h {mins:02d}m"
    days, hours = divmod(hours, 24)
    return f"{days}d {hours}h"


def object_name(run: Run, view: ViewConfig, object_id: str) -> str:
    if object_id in view.focus:
        return view.focus[object_id]
    return f"{run.labels.get(object_id, '?').replace('_', ' ')} #{object_id}"


def join_names(names: list[str]) -> str:
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


def decap(text: str) -> str:
    """'Kitchen counter' -> 'kitchen counter', but leave acronyms such as 'TV stand' alone."""
    return text[:1].lower() + text[1:] if text[:2] != text[:2].upper() else text


def coverage_summary(run: Run, view: ViewConfig, visit_index: int) -> str:
    """One short line, e.g. "Desk and kitchen counter searched · 2 of 6 objects seen"."""
    observation = run.visits[visit_index]["observation"]
    patches = [p.get("label", p["id"]) for p in observation.get("inspected_patches", [])]
    room_label = {room.id: room.label for room in view.rooms}
    rooms = [room_label.get(r, r.replace("_", " ")) for r in observation["inspected_room_ids"]]
    if visit_index not in run.scored_visits:
        where = "Full map"
    else:
        names = patches + rooms
        names = [n[:1].upper() + n[1:] for n in names[:1]] + [decap(n) for n in names[1:]]
        where = f"{join_names(names)} searched" if names else "Nothing searched"
    seen_ids = {o["id"] for o in observation["observed_objects"]}
    rows = run.rows.get((visit_index, "prior"))
    present = set(rows) if rows else seen_ids
    universe = [o for o in view.focus if o in present] if view.focus else sorted(present)
    seen = sum(1 for o in universe if o in seen_ids)
    return f"{where} · {seen} of {len(universe)} objects seen"


# --------------------------------------------------------------------------- #
# Visit groups (jump shortcuts)
# --------------------------------------------------------------------------- #

GROUP_SHORTCUTS = (
    ("settled", "Settled"),
    ("mixed", "Seen + hidden"),
    ("all_missed", "All missed"),
)


def visit_groups(run: Run, view: ViewConfig, move_threshold: float) -> tuple[dict[int, str], str]:
    """visit_index -> group, and where the groups come from.

    Curated runs use the saved diagnostics (focus objects away from home). Older runs fall
    back to changes since last seen: tracked objects (the focus list, else every object)
    whose true position is more than the move threshold from where they were last seen.
    """
    if run.schedule is not None:
        groups = {v["visit_index"]: v["group"] for v in run.schedule["visits"] if "group" in v}
        return groups, "focus objects away from their 06:00 placement (saved in `schedule.json`)"
    groups = {}
    for visit in run.scored_visits:
        rows = run.rows.get((visit, "prior"), {})
        last_seen = run.visits[visit]["before"]["last_seen"]
        tracked = [o for o in (view.focus or rows) if o in rows and o in last_seen]
        changed = [o for o in tracked
                   if math.dist(last_seen[o]["object"]["position_xyz"], rows[o]["true_xyz"]) > move_threshold]
        seen = sum(1 for o in changed if rows[o]["observed_this_visit"])
        hidden = len(changed) - seen
        groups[visit] = ("settled" if not changed else "all_seen" if not hidden
                         else "mixed" if seen else "all_missed")
    subject = "focus objects" if view.focus else "objects"
    return groups, f"{subject} moved more than {move_threshold:g} {view.units} since last seen"


def jump_to(visit: int) -> None:
    st.session_state["visit"] = visit


# --------------------------------------------------------------------------- #
# Maps
# --------------------------------------------------------------------------- #


@dataclass
class MapState:
    """Everything both maps draw for one visit, shared by both maps."""

    truth: dict[str, tuple[float, float]]  # object -> actual map position
    observed: dict[str, bool]
    shown: list[str]  # objects drawn, focus objects first
    labelled: set[str]  # objects drawn with a text label
    selected: str | None
    inspected_rooms: set[str]
    patches: list[dict]


def base_figure(title: str, view: ViewConfig, x_range, y_range, state: MapState, room_labels) -> go.Figure:
    fig = go.Figure()
    y_lo, y_hi = y_range
    axis_common = dict(
        zeroline=False, showline=True, linecolor="#c4c8ce", mirror=True, constrain="domain",
        tickfont=dict(color=INK_SOFT, size=12), title_font=dict(color=INK_SOFT, size=12),
    )
    if view.show_grid:
        grid = dict(
            showgrid=False, dtick=view.grid_step, tick0=0,
            minor=dict(showgrid=True, tick0=view.grid_step / 2, dtick=view.grid_step, gridcolor="#dcdfe3"),
        )
    else:
        grid = dict(showgrid=not view.has_geometry, gridcolor="#f0f1f3")
    fig.update_layout(
        title=dict(text=f"<b>{title}</b>", x=0.01, font=dict(size=15, color=INK)),
        height=MAP_HEIGHT,
        margin=dict(l=56, r=10, t=38, b=46),
        showlegend=False,
        hovermode="closest",
        hoverlabel=dict(bgcolor="white", font=dict(color=INK, size=12), bordercolor="#c4c8ce", align="left"),
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis=dict(title=f"{view.axis_labels[0]} ({view.units})", range=list(x_range), **axis_common, **grid),
        yaxis=dict(
            title=f"{view.axis_labels[1]} ({view.units})",
            range=[y_hi, y_lo] if view.reverse_vertical_axis else [y_lo, y_hi],
            scaleanchor="x", scaleratio=1, **axis_common, **grid,
        ),
        uirevision="map",  # keep zoom/pan while scrubbing
        clickmode="event+select",
        dragmode="pan",
    )
    add_house(fig, view, state, room_labels)
    return fig


def add_house(fig: go.Figure, view: ViewConfig, state: MapState, room_labels: dict[str, dict]) -> None:
    """Identical layout on both maps: floor plan, muted furniture, room outlines, searched areas."""
    images = []
    if view.floor_plan:
        x0, x1, y0, y1 = view.floor_plan.extent
        images.append(dict(
            source=view.floor_plan.source, xref="x", yref="y",
            x=x0, y=y0 if view.reverse_vertical_axis else y1, sizex=x1 - x0, sizey=y1 - y0,
            xanchor="left", yanchor="top", sizing="stretch", layer="below", opacity=view.floor_plan.opacity,
        ))
    for item in view.furniture:
        images.append(dict(
            source=sprite_uri(item.kind, item.rotation), xref="x", yref="y",
            x=item.center[0], y=item.center[1], sizex=item.size[0], sizey=item.size[1],
            xanchor="center", yanchor="middle", sizing="stretch", layer="below", opacity=FURNITURE_OPACITY,
        ))
    if images:
        fig.update_layout(images=images)

    for room in view.rooms:
        inspected = room.id in state.inspected_rooms
        path = "M " + " L ".join(f"{x},{y}" for x, y in room.polygon) + " Z"
        fig.add_shape(
            type="path", path=path, layer="below",
            fillcolor=tint(ACCENT, 0.08) if inspected else ROOM_FILL,
            line=dict(color=tint(ACCENT, 0.6) if inspected else ROOM_LINE, width=1, dash="dot"),
        )
        fig.add_annotation(
            **room_labels[room.id], xref="x", yref="y", text=room.label, showarrow=False,
            font=dict(size=11, color=ACCENT if inspected else INK_SOFT),
        )
    for patch in state.patches:
        x0, x1, y0, y1 = patch_rect(patch, view)
        fig.add_shape(
            type="rect", x0=x0, x1=x1, y0=y0, y1=y1, layer="below",
            fillcolor=tint(ACCENT, 0.14), line=dict(color=ACCENT, width=1.5),
        )
        fig.add_annotation(
            x=x0, y=y1 if not view.reverse_vertical_axis else y0, xref="x", yref="y",
            text=patch.get("label", patch["id"]), showarrow=False, xanchor="left", yanchor="bottom",
            font=dict(size=10, color=ACCENT), yshift=1,
        )


def empty_message(fig: go.Figure, text: str) -> None:
    fig.add_annotation(
        text=text, xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
        font=dict(size=14, color=INK_SOFT), bgcolor="rgba(255,255,255,0.85)",
    )


LABEL_POSITIONS = ("top center", "bottom center", "middle right", "middle left")


def label_positions(points: dict[str, tuple[float, float]], order: list[str], span: float) -> dict[str, str]:
    """Greedy text placement so labels of nearby markers do not sit on top of each other."""
    offset = 0.022 * span
    shift = {"top center": (0, 1), "bottom center": (0, -1), "middle right": (2.2, 0), "middle left": (-2.2, 0)}
    placed: list[tuple[float, float]] = []
    result = {}
    for object_id in order:
        x, y = points[object_id]
        best, best_clearance = LABEL_POSITIONS[0], -1.0
        for position in LABEL_POSITIONS:
            dx, dy = shift[position]
            anchor = (x + dx * offset, y + dy * offset)
            clearance = min((math.dist(anchor, p) for p in placed), default=math.inf)
            if clearance > 2.5 * offset:
                best = position
                break
            if clearance > best_clearance:
                best, best_clearance = position, clearance
        dx, dy = shift[best]
        placed.append((x + dx * offset, y + dy * offset))
        result[object_id] = best
    return result


def add_objects(fig, run: Run, view: ViewConfig, state: MapState, points: dict[str, tuple[float, float]],
                symbols: dict[str, str], hover: dict[str, str], span: float) -> None:
    """Muted other objects, then labelled tracked objects, then the selection ring on top."""
    others = [o for o in state.shown if o in points and o not in state.labelled and o not in view.focus]
    tracked = [o for o in state.shown if o in points and o not in others]
    if others:
        fig.add_trace(go.Scatter(
            x=[points[o][0] for o in others], y=[points[o][1] for o in others], mode="markers",
            marker=dict(size=6, color=OTHER if view.focus else OBJECT,
                        symbol=[symbols[o] for o in others], line=dict(width=1, color=OTHER if view.focus else OBJECT)),
            customdata=others, hovertext=[hover[o] for o in others], hovertemplate="%{hovertext}<extra></extra>",
            selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
        ))
    if tracked:
        positions = label_positions(points, tracked, span)
        fig.add_trace(go.Scatter(
            x=[points[o][0] for o in tracked], y=[points[o][1] for o in tracked],
            mode="markers+text",
            text=[object_name(run, view, o) if o in state.labelled else "" for o in tracked],
            textposition=[positions[o] for o in tracked],
            textfont=dict(size=11, color=INK),
            marker=dict(size=9, color=OBJECT, symbol=[symbols[o] for o in tracked], line=dict(width=1.6, color=OBJECT)),
            customdata=tracked, hovertext=[hover[o] for o in tracked], hovertemplate="%{hovertext}<extra></extra>",
            selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
        ))
    if state.selected in points:
        x, y = points[state.selected]
        fig.add_trace(go.Scatter(
            x=[x], y=[y], mode="markers", hoverinfo="skip",
            marker=dict(size=24, symbol="circle-open", color=INK, line=dict(width=2.5)),
        ))
        if state.selected not in state.labelled:
            fig.add_annotation(
                x=x, y=y, xref="x", yref="y", text=f"<b>{object_name(run, view, state.selected)}</b>",
                showarrow=False, yshift=18, font=dict(size=12, color=INK), bgcolor="rgba(255,255,255,0.85)",
            )


def actual_figure(run, view, state: MapState, x_range, y_range, room_labels) -> go.Figure:
    """True positions: filled = seen this visit, hollow = hidden. Independent of the phase."""
    fig = base_figure("Actual", view, x_range, y_range, state, room_labels)
    points = {o: state.truth[o] for o in state.shown if o in state.truth}
    if not points:
        empty_message(fig, "No objects to show")
        return fig
    symbols = {o: "circle" if state.observed.get(o) else "circle-open" for o in points}
    hover = {
        o: f"<b>{object_name(run, view, o)}</b><br>{'seen this visit' if state.observed.get(o) else 'hidden this visit'}"
        for o in points
    }
    add_objects(fig, run, view, state, points, symbols, hover, x_range[1] - x_range[0])
    return fig


def prediction_figure(run, view, state: MapState, rows: dict[str, dict], x_range, y_range, room_labels
                      ) -> go.Figure:
    """Top-1 predictions: filled = within the miss threshold of the truth, crossed = a miss."""
    fig = base_figure("Predicted", view, x_range, y_range, state, room_labels)
    if not rows:
        empty_message(fig, "Initialization visit: nothing is predicted")
        return fig
    points = {o: project(rows[o]["predicted_locations"][0]["xyz"], view)
              for o in state.shown if o in rows and rows[o]["predicted_locations"]}
    if not points:
        empty_message(fig, "No predictions for the shown objects")
        return fig

    def missed(o: str) -> bool:
        error = rows[o]["pred_xyz_error"]
        return view.miss_threshold is not None and error is not None and error > view.miss_threshold

    symbols = {o: "circle-x-open" if missed(o) else "circle" for o in points}
    hover = {
        o: f"<b>{object_name(run, view, o)}</b><br>top-1 error {fmt_error(rows[o]['pred_xyz_error'], view.units)}"
        for o in points
    }
    # The selected object's lower-ranked candidates, faint, under the markers.
    selected = state.selected
    if selected in rows and len(rows[selected]["predicted_locations"]) > 1:
        rest = rows[selected]["predicted_locations"][1:]
        fig.add_trace(go.Scatter(
            x=[project(c["xyz"], view)[0] for c in rest], y=[project(c["xyz"], view)[1] for c in rest],
            mode="markers", marker=dict(size=10, symbol="diamond-open", color=INK_SOFT, line=dict(width=1.4)),
            hovertext=[f"<b>{object_name(run, view, selected)}</b><br>candidate {r} · conf {c.get('confidence', 0):.2f}"
                       for r, c in enumerate(rest, start=2)],
            hovertemplate="%{hovertext}<extra></extra>",
            selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
        ))
    add_objects(fig, run, view, state, points, symbols, hover, x_range[1] - x_range[0])
    return fig


def select_from_map(chart_key: str) -> None:
    points = st.session_state[chart_key]["selection"]["points"]
    ids = [p.get("customdata") for p in points if isinstance(p.get("customdata"), str)]
    if ids:
        st.session_state["selected"] = ids[0]


# --------------------------------------------------------------------------- #
# Room labels
# --------------------------------------------------------------------------- #

LABEL_CHAR_PX = 6.3
LABEL_HEIGHT_PX = 16
NOMINAL_PLOT_PX = 640


def place_room_labels(view: ViewConfig, density_points: list[tuple[float, float]], x_range) -> dict[str, dict]:
    """Put each room label in the inside corner with the fewest markers, fixed for the whole run."""
    units_per_px = (x_range[1] - x_range[0]) / NOMINAL_PLOT_PX
    placements = {}
    for room in view.rooms:
        xs = [p[0] for p in room.polygon]
        ys = [p[1] for p in room.polygon]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        w = len(room.label) * LABEL_CHAR_PX * units_per_px
        h = LABEL_HEIGHT_PX * units_per_px
        visual_top, visual_bottom = (y0, y1) if view.reverse_vertical_axis else (y1, y0)
        step = 1 if view.reverse_vertical_axis else -1  # from the top edge into the room
        corners = []
        for vert, y_edge in (("top", visual_top), ("bottom", visual_bottom)):
            inward = step if vert == "top" else -step
            ylo, yhi = sorted((y_edge, y_edge + inward * h))
            for horiz in ("left", "right"):
                xlo, xhi = (x0, x0 + w) if horiz == "left" else (x1 - w, x1)
                count = sum(1 for px, py in density_points if xlo <= px <= xhi and ylo <= py <= yhi)
                corners.append((count, vert, horiz, y_edge))
        _, vert, horiz, y_edge = min(corners, key=lambda c: c[0])
        placements[room.id] = dict(
            x=x0 if horiz == "left" else x1, y=y_edge, xanchor=horiz, yanchor=vert,
            xshift=4 if horiz == "left" else -4, yshift=-3 if vert == "top" else 3,
        )
    return placements


def run_density(evaluation_rows: list[dict], view: ViewConfig) -> list[tuple[float, float]]:
    points = set()
    for row in evaluation_rows:
        points.add(tuple(round(v, 2) for v in project(row["true_xyz"], view)))
        if row["predicted_locations"]:
            points.add(tuple(round(v, 2) for v in project(row["predicted_locations"][0]["xyz"], view)))
    return sorted(points)


# --------------------------------------------------------------------------- #
# Object inspector
# --------------------------------------------------------------------------- #


def render_inspector(run: Run, view: ViewConfig, visit_index: int, phase: str, options: list[str]) -> None:
    st.markdown("**Object inspector**")
    c_pick, c_body = st.columns([1, 2.6], gap="large")
    with c_pick:
        st.selectbox(
            "Object", options=[None] + options, key="selected", label_visibility="collapsed",
            format_func=lambda o: "Select an object…" if o is None else object_name(run, view, o),
            help="Or click a marker on either map. The selection stays fixed while you scrub.",
        )
    selected = st.session_state["selected"]
    if selected is None:
        c_body.caption("Select an object here or click one on a map to highlight it on both maps.")
        return

    record = run.visits[visit_index]
    rows = run.rows.get((visit_index, phase), {})
    observed_ids = {o["id"] for o in record["observation"]["observed_objects"]}
    present = selected in rows or selected in observed_ids
    with c_body:
        name = object_name(run, view, selected)
        if not present:
            st.markdown(f"**{name}** is not in the scene at this visit.")
            return
        seen = record["before"]["last_seen"].get(selected)
        if seen is None:
            last = "never, before this visit"
        else:
            x, y = project(seen["object"]["position_xyz"], view)
            ago = record["before"]["time_minutes"] - seen["observed_at_minutes"]
            last = (f"{fmt_since(ago)} ago at visit {seen['observed_visit_index']}, "
                    f"at ({x:.2f}, {y:.2f})" + (f" in {seen['object']['room_id'].replace('_', ' ')}"
                                                 if seen["object"].get("room_id") else ""))
        facts = [
            f"**Last seen:** {last}",
            f"**Observed this visit:** {'yes' if selected in observed_ids else 'no'}",
        ]
        row = rows.get(selected)
        if row is not None:
            facts.append(f"**Top-1 error ({PHASE_LABELS[phase].lower()}):** {fmt_error(row['pred_xyz_error'], view.units)}"
                         + ("" if row["predicted_locations"] else " · abstained (no candidates)"))
        away = away_detail(run, visit_index, selected)
        if away:
            facts.append(f"**Away from home:** {away}")
        st.markdown("  \n".join(facts))
        if row is not None and row["predicted_locations"]:
            truth = row["true_xyz"]
            st.dataframe(
                [
                    {
                        "Rank": rank,
                        view.axis_labels[0]: round(project(c["xyz"], view)[0], 2),
                        view.axis_labels[1]: round(project(c["xyz"], view)[1], 2),
                        "Confidence": c.get("confidence"),
                        f"Distance to truth ({view.units})": round(math.dist(c["xyz"], truth), 2),
                    }
                    for rank, c in enumerate(row["predicted_locations"], start=1)
                ],
                hide_index=True, width="stretch", height=min(38 + 35 * len(row["predicted_locations"]), 220),
            )
        elif row is None:
            st.caption("Initialization visit: no predictions.")


def away_detail(run: Run, visit_index: int, object_id: str) -> str | None:
    """Curated runs only: where an away object is now versus its home placement."""
    if run.schedule is None:
        return None
    entry = next((v for v in run.schedule["visits"] if v.get("visit_index") == visit_index), None)
    if entry is None or "away_objects" not in entry:
        return None
    for item in entry["away_objects"]:
        if item["id"] == object_id:
            def where(p):
                if not p:
                    return "?"
                label = (p.get("support_label") or "?").replace("_", " ")
                return label + (f" ({p['room_id'].replace('_', ' ')})" if p.get("room_id") else "")
            if "home" in item:
                return f"now on/in {where(item.get('now'))}; home is {where(item.get('home'))}"
            return "yes"
    return "no, at its home placement"


# --------------------------------------------------------------------------- #
# Metrics tab
# --------------------------------------------------------------------------- #

SLATE = "#4b5563"
MOVEMENT_METRICS = (
    # key, label, dash, width
    ("precision", "Precision", "dash", 1.8),
    ("recall", "Recall", "dot", 2.0),
    ("f1", "F1", "solid", 2.6),
)
SELECTION_LINE = "#9aa1a9"
DAY_LINE = "#e6e9ec"
GRID = "#eef0f2"
MISSING_TICK = "#b9bfc7"
PLOT_HEIGHT = 180
MARGIN = dict(l=70, r=18, t=8)
BOTTOM_AXIS_SPACE = 72


class SummariesUnavailable(Exception):
    pass


@st.cache_data(show_spinner=False)
def load_summaries(run_dir: str) -> list[dict]:
    path = Path(run_dir) / "summaries.json"
    if not path.is_file():
        raise SummariesUnavailable(f"`{path}` was not found. Re-export the run to get per-visit metrics.")
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise SummariesUnavailable(f"`{path}` is not valid JSON: {exc}") from exc
    if not isinstance(data, list) or not all(
        isinstance(s, dict) and {"visit_index", "day_id", "prior", "posterior"} <= s.keys() for s in data
    ):
        raise SummariesUnavailable(f"`{path}` does not have the benchmark's per-visit summary layout.")
    return data


def benchmark_metric_defaults() -> dict | None:
    """Thresholds the benchmark scores with, read from `summarize_visits` (the export does not record them)."""
    try:
        import inspect

        from scene_bench.evaluation.metrics import summarize_visits
    except ImportError:
        return None
    params = inspect.signature(summarize_visits).parameters
    return {name: params[name].default for name in ("move_threshold_m", "hit_radius_m", "ks")}


def swatch(color: str, dash: str = "solid", width: float = 2, muted: bool = False) -> str:
    style = {"solid": "solid", "dash": "dashed", "dot": "dotted"}[dash]
    return (
        f"<span style='display:inline-block;width:24px;border-top:{max(width, 1.5):.1f}px {style} {color};"
        f"vertical-align:middle;margin-right:5px;opacity:{0.45 if muted else 1}'></span>"
    )


def legend_html(items: list[dict]) -> str:
    parts = []
    for item in items:
        mark = swatch(item["color"], item["dash"], item["width"], bool(item.get("absent")))
        text = f"{item['label']} — {item['absent']}" if item.get("absent") else item["label"]
        color = f"color:{INK_SOFT};" if item.get("absent") else ""
        parts.append(f"<span style='white-space:nowrap;{color}'>{mark}{text}</span>")
    return "<span style='font-size:0.9rem'>" + " &nbsp;&nbsp; ".join(parts) + "</span>"


def select_visit_from_chart(chart_key: str) -> None:
    points = st.session_state[chart_key]["selection"]["points"]
    if points:
        st.session_state["visit"] = int(round(points[0]["x"]))


def metric_figure(series: list[dict], *, visits: list[int], selected: int | None,
                  day_spans: list[tuple[int, int, int]], rate: bool, units: str, bottom: bool,
                  where: dict[int, str]) -> go.Figure:
    """One aligned chart. Undefined values break the line and get a muted tick below the plot."""
    fig = go.Figure()
    values = [v for s in series for v in s["y"] if v is not None]
    top = 1.0 if rate else (max(values, default=0) or 1.0)
    floor = -0.14 * top
    y_range = [floor, top * 1.06]

    for s in series:
        if all(v is None for v in s["y"]):
            continue  # explained in the legend instead
        fig.add_trace(go.Scatter(
            x=visits, y=s["y"], mode="lines+markers", connectgaps=False, name=s["label"],
            line=dict(color=s["color"], width=s["width"], dash=s["dash"]),
            marker=dict(size=14, color=s["color"], opacity=0),  # invisible hit targets
            selected=dict(marker=dict(opacity=0)), unselected=dict(marker=dict(opacity=0)),
            hovertext=s["hover"], hovertemplate="%{hovertext}<extra></extra>",
        ))
        ys = s["y"]
        lone = [i for i, v in enumerate(ys)
                if v is not None and (i == 0 or ys[i - 1] is None) and (i == len(ys) - 1 or ys[i + 1] is None)]
        if lone:  # a value with undefined neighbours has no segment: draw a dot so it reads as a value
            fig.add_trace(go.Scatter(
                x=[visits[i] for i in lone], y=[ys[i] for i in lone], mode="markers",
                marker=dict(size=5, color=s["color"]),
                selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
                hovertext=[s["hover"][i] for i in lone], hovertemplate="%{hovertext}<extra></extra>",
            ))

    partial_series = [s for s in series if any(v is None for v in s["y"]) and any(v is not None for v in s["y"])]
    tick_x, tick_text = [], []
    for i, visit in enumerate(visits):
        gaps = [f"{s['label']} ({s['reasons'][i]})" for s in partial_series if s["y"][i] is None]
        if gaps:
            tick_x.append(visit)
            tick_text.append(f"<b>{where[visit]}</b><br>Undefined: " + "<br>".join(gaps))
    if tick_x:
        fig.add_trace(go.Scatter(
            x=tick_x, y=[floor * 0.55] * len(tick_x), mode="markers",
            marker=dict(symbol="line-ns-open", size=9, color=MISSING_TICK, line=dict(width=1.6, color=MISSING_TICK)),
            selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
            hovertext=tick_text, hovertemplate="%{hovertext}<extra></extra>",
        ))

    for _, start, _ in day_spans[1:]:
        fig.add_vline(x=start - 0.5, line=dict(color=DAY_LINE, width=1))
    if selected is not None:
        fig.add_vline(x=selected, line=dict(color=SELECTION_LINE, width=1))
        i = visits.index(selected)
        for s in series:
            if s["y"][i] is not None:
                fig.add_trace(go.Scatter(
                    x=[selected], y=[s["y"][i]], mode="markers",
                    marker=dict(size=8, color=s["color"], line=dict(color="white", width=1.5)),
                    selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
                    hovertext=[s["hover"][i]], hovertemplate="%{hovertext}<extra></extra>",
                ))

    bottom_margin = BOTTOM_AXIS_SPACE if bottom else 4
    if bottom:
        for day_number, start, end in day_spans:
            fig.add_annotation(
                x=(start + end) / 2, y=0, xref="x", yref="paper", yanchor="top", yshift=-24, showarrow=False,
                text=f"day {day_number}", font=dict(size=11, color=INK_SOFT),
            )
    if rate:
        y_ticks = dict(tickvals=[0, 0.25, 0.5, 0.75, 1], tickformat=".0%")
    else:
        y_ticks = dict(nticks=4, rangemode="normal", ticksuffix=f" {units}", tickformat="~g")
    fig.update_layout(
        height=PLOT_HEIGHT + MARGIN["t"] + bottom_margin,
        margin=dict(**MARGIN, b=bottom_margin),
        showlegend=False, plot_bgcolor="white", paper_bgcolor="white", hovermode="closest",
        hoverlabel=dict(bgcolor="white", font=dict(color=INK, size=12), bordercolor="#c4c8ce", align="left"),
        clickmode="event+select", dragmode=False,
        xaxis=dict(
            range=[visits[0] - 0.8, visits[-1] + 0.8], dtick=5, tick0=0, showgrid=False, zeroline=False,
            showline=bottom, linecolor="#c4c8ce", showticklabels=bottom, ticks="outside" if bottom else "",
            ticklen=3, tickcolor="#c4c8ce", tickfont=dict(color=INK_SOFT, size=12), automargin=False,
            title=dict(text="Visit" if bottom else "", font=dict(size=12, color=INK_SOFT), standoff=28),
        ),
        yaxis=dict(range=y_range, gridcolor=GRID, gridwidth=1, zeroline=False, showline=False,
                   tickfont=dict(color=INK_SOFT, size=12), automargin=False, **y_ticks),
    )
    return fig


def render_metrics(run: Run, view: ViewConfig, run_dir: Path, visit_index: int, phase: str,
                   groups: dict[int, str], group_source: str) -> None:
    if run.schedule is not None:
        render_schedule_summary(run.schedule)
    try:
        summaries = sorted(load_summaries(str(run_dir.resolve())), key=lambda s: s["visit_index"])
    except SummariesUnavailable as exc:
        st.warning(f"Metrics are unavailable: {exc} The Scene tab still works.")
        return
    summaries = [s for s in summaries if s["visit_index"] in run.scored_visits]
    if not summaries:
        st.info("This run has no scored visits to chart.")
        return

    visits = [s["visit_index"] for s in summaries]
    ks = sorted({int(k) for s in summaries for p in PHASES for k in s[p]["all_objects"]["hit_at_k"]})
    day_spans: list[tuple[int, int, int]] = []
    for s in summaries:
        number = run.day_order.index(s["day_id"]) + 1
        if day_spans and day_spans[-1][0] == number:
            day_spans[-1] = (number, day_spans[-1][1], s["visit_index"])
        else:
            day_spans.append((number, s["visit_index"], s["visit_index"]))
    where = {s["visit_index"]: f"Visit {s['visit_index']} · day {run.day_order.index(s['day_id']) + 1}" for s in summaries}
    selected = visit_index if visit_index in visits else None
    defaults = benchmark_metric_defaults()
    radius = f"{defaults['hit_radius_m']:g} {view.units}" if defaults else "the hit radius"

    st.markdown(
        f"<span style='color:{INK_SOFT}'>{PHASE_LABELS[phase]} · per-visit values as saved · "
        "click a line to open that visit</span>", unsafe_allow_html=True,
    )
    with st.expander("Metric definitions"):
        move = f"{defaults['move_threshold_m']:g} {view.units}" if defaults else "the move threshold"
        st.markdown(
            f"""- **Movement detection:** an object *moved* if its true position is more than {move} from where it was
  last seen before the visit; the model *predicts a move* if its top-1 candidate is that far from the last-seen
  position. Precision = tp / (tp + fp), recall = tp / (tp + fn), F1 = 2tp / (2tp + fp + fn).
- **Median top-1 XYZ error:** median distance from the top-ranked candidate to the true position.
- **Accuracy@K:** share of objects with any of the top K candidates within {radius} of the true position
  (saved as `hit_at_k`).
- **Before looking** scores every object; **After looking** scores only objects *not observed* this visit.
- **Undefined values** (an empty denominator) break the line and get a muted tick under the chart; hover it for
  the reason. A real 0 is drawn on the 0% line.
- **Visit groups** use {group_source}. The away-from-home count is a schedule diagnostic, separate from the
  movement metric above.
- Thresholds are the benchmark's `summarize_visits` defaults; the run export does not record them."""
        )

    def chart(name: str, fig: go.Figure) -> None:
        key = f"metric::{name}::{visit_index}::{phase}"  # fresh widget per visit, so old clicks don't linger
        st.plotly_chart(fig, key=key, on_select=partial(select_visit_from_chart, key), selection_mode="points",
                        config={"displaylogo": False, "displayModeBar": False})

    def title_row(title: str, legend: str, controls: int = 0):
        cols = st.columns([5.2] + [1.25] * controls, vertical_alignment="bottom") if controls else [st.container()]
        cols[0].markdown(f"**{title}** &nbsp;&nbsp; {legend}", unsafe_allow_html=True)
        return cols[1:]

    pct = lambda v: f"{v:.1%}"  # noqa: E731
    noun = lambda subset: "movers" if subset == "movers" else "objects"  # noqa: E731

    # 1. Movement detection: one color, line style per metric.
    reasons = {"precision": "no predicted moves", "recall": "no actual movers", "f1": "no predicted or actual moves"}
    series, legend = [], []
    for metric, label, dash, width in MOVEMENT_METRICS:
        ys = [s[phase]["movement"][metric] for s in summaries]
        counts = [s[phase]["movement"]["counts"] for s in summaries]
        series.append(dict(
            label=label, color=SLATE, dash=dash, width=width, y=ys, reasons=[reasons[metric]] * len(ys),
            hover=[f"<b>{label}</b><br>{where[s['visit_index']]}<br>{'undefined' if v is None else pct(v)}<br>"
                   f"tp {c['tp']} · fp {c['fp']} · fn {c['fn']}" for s, v, c in zip(summaries, ys, counts)],
        ))
        legend.append(dict(label=label, color=SLATE, dash=dash, width=width,
                           absent=reasons[metric] if all(v is None for v in ys) else None))
    title_row("Movement detection: precision / recall / F1", legend_html(legend))
    chart("movement", metric_figure(series, visits=visits, selected=selected, day_spans=day_spans, rate=True,
                                    units=view.units, bottom=False, where=where))

    def single_legend(s):
        absent = s["reasons"][0] if all(v is None for v in s["y"]) else None
        return legend_html([dict(label=s["label"], color=SLATE, dash="solid", width=2.4, absent=absent)])

    # 2. Median top-1 XYZ error.
    st.session_state.setdefault("err_subset", "all_objects")
    subset = st.session_state["err_subset"]
    ys = [s[phase][subset]["median_xyz_error"] for s in summaries]
    err = dict(
        label=f"Median top-1 error, {noun(subset)}", color=SLATE, dash="solid", width=2.4, y=ys,
        reasons=[f"no {noun(subset)} scored" if s[phase][subset]["num_scored"] == 0 else "no saved errors"
                 for s in summaries],
        hover=[f"<b>Median top-1 error</b><br>{where[s['visit_index']]}<br>"
               f"{'undefined' if v is None else f'{v:.2f} {view.units}'}<br>{s[phase][subset]['num_scored']} "
               f"{noun(subset)} scored" for s, v in zip(summaries, ys)],
    )
    (c_err,) = title_row(f"XYZ error ({view.units})", single_legend(err), controls=1)
    with c_err:
        st.segmented_control("Objects", options=("all_objects", "movers"), required=True, key="err_subset",
                             format_func=lambda o: "All" if o == "all_objects" else "Movers",
                             label_visibility="collapsed")
    chart("error", metric_figure([err], visits=visits, selected=selected, day_spans=day_spans, rate=False,
                                 units=view.units, bottom=False, where=where))

    # 3. Accuracy@K.
    st.session_state.setdefault("hit_subset", "all_objects")
    if st.session_state.get("hit_k") not in ks:
        st.session_state["hit_k"] = ks[0]
    k, subset = st.session_state["hit_k"], st.session_state["hit_subset"]
    ys = [s[phase][subset]["hit_at_k"].get(str(k)) for s in summaries]
    hit = dict(
        label=f"Accuracy@{k}, {noun(subset)}", color=SLATE, dash="solid", width=2.4, y=ys,
        reasons=[f"no {noun(subset)} scored"] * len(ys),
        hover=[f"<b>Accuracy@{k}</b><br>{where[s['visit_index']]}<br>{'undefined' if v is None else pct(v)}<br>"
               f"{s[phase][subset]['num_scored']} {noun(subset)} scored" for s, v in zip(summaries, ys)],
    )
    c_k, c_hit = title_row(f"Accuracy@{k} within {radius}", single_legend(hit), controls=2)
    with c_k:
        st.segmented_control("K", options=ks, required=True, key="hit_k", format_func=lambda v: f"K={v}",
                             label_visibility="collapsed")
    with c_hit:
        st.segmented_control("Objects", options=("all_objects", "movers"), required=True, key="hit_subset",
                             format_func=lambda o: "All" if o == "all_objects" else "Movers",
                             label_visibility="collapsed")
    chart("hit", metric_figure([hit], visits=visits, selected=selected, day_spans=day_spans, rate=True,
                               units=view.units, bottom=True, where=where))


def render_schedule_summary(schedule: dict) -> None:
    """Quota, gaps and diagnostic-group counts of a curated run."""
    summary = schedule["summary"]
    labels = summary.get("group_labels", {})
    buckets = " · ".join(
        f"{b} away {summary['bucket_achieved'][b]}/{summary['bucket_targets'][b]}" for b in summary["bucket_targets"]
    )
    gaps = summary.get("gaps", {})
    gap_text = (f" · same-day gaps median {gaps['median']:g} min (min {gaps['min']:g}, max {gaps['max']:g})"
                if gaps.get("count") else "")
    st.markdown(
        f"**Curated schedule** · {summary['scored_visits']} of {summary['target_scored_visits']} scored visits · "
        f"{buckets}{gap_text}"
    )
    cols = st.columns(len(summary["groups"]))
    for col, (group, count) in zip(cols, summary["groups"].items()):
        col.metric(labels.get(group, group), count)


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #


def main() -> None:
    st.set_page_config(page_title="Scene viewer", layout="wide")
    st.markdown("<style>.block-container{padding-top:1.1rem;padding-bottom:0.5rem}</style>", unsafe_allow_html=True)

    args = parse_args()
    run_dir = Path(args.run_dir)
    if not run_dir.is_dir():
        fail(f"Run directory not found: `{run_dir}`")
    view = load_view_config(Path(args.view_config))
    try:
        visit_records, evaluation_rows = load_run(str(run_dir.resolve()))
    except FileNotFoundError as exc:
        fail(f"Run is missing `{Path(str(exc)).name}` (looked in `{run_dir}`)")
    except json.JSONDecodeError as exc:
        fail(f"Could not parse run files in `{run_dir}`: {exc}")
    if not visit_records:
        fail(f"`{run_dir / 'visit_records.json'}` contains no visits")

    run = build_run(visit_records, evaluation_rows, load_schedule(str(run_dir.resolve())))
    x_range, y_range = axis_bounds(visit_records, evaluation_rows, view)
    room_labels = place_room_labels(view, run_density(evaluation_rows, view), x_range) if view.rooms else {}
    visit_indices = sorted(run.visits)
    scored = set(run.scored_visits)
    defaults = benchmark_metric_defaults()
    groups, group_source = visit_groups(run, view, defaults["move_threshold_m"] if defaults else 0.1)

    st.session_state.setdefault("visit", visit_indices[0])
    st.session_state.setdefault("phase", "prior")
    st.session_state.setdefault("selected", None)
    st.session_state.setdefault("show_all", not view.focus)
    st.session_state.setdefault("tab", "Scene")

    # ---- Visit scrubber, phase and jump shortcuts (drive both tabs) ---------- #
    c_visit, c_phase = st.columns([5, 1.6], vertical_alignment="bottom")
    with c_visit:
        visit_index = st.select_slider(
            "Visit", options=visit_indices, key="visit",
            format_func=lambda i: f"{i} · init" if i not in scored else str(i),
        )
    with c_phase:
        phase = st.segmented_control("Prediction", options=PHASES, required=True, key="phase",
                                     format_func=PHASE_LABELS.get)

    record = run.visits[visit_index]
    before = record["before"]
    c_head, *c_jumps = st.columns([4.2, 1, 1, 1], vertical_alignment="center")
    with c_head:
        day_number = run.day_order.index(before["day_id"]) + 1
        status = "" if visit_index in scored else " · initialization, not scored"
        st.markdown(
            f"**Visit {visit_index}** · day {day_number}/{len(run.day_order)} · "
            f"{fmt_clock(before['time_of_day_minutes'])}{status}  \n"
            f"{coverage_summary(run, view, visit_index)}"
        )
    for col, (group, label) in zip(c_jumps, GROUP_SHORTCUTS):
        members = [v for v in visit_indices if groups.get(v) == group]
        later = [v for v in members if v > visit_index]
        target = later[0] if later else (members[0] if members else None)
        col.button(
            f"{label} · {len(members)}", key=f"jump::{group}", width="stretch",
            disabled=target is None or target == visit_index,
            on_click=jump_to, args=(target,) if target is not None else (visit_index,),
            help=f"Jump to the next visit in this group ({group_source}). The replay stays chronological.",
        )

    scene_tab, metrics_tab = st.tabs(["Scene", "Metrics"], key="tab", on_change="rerun")
    with scene_tab:
        render_scene(run, view, visit_index, phase, x_range, y_range, room_labels)
    with metrics_tab:
        render_metrics(run, view, run_dir, visit_index, phase, groups, group_source)


def render_scene(run: Run, view: ViewConfig, visit_index: int, phase: str, x_range, y_range, room_labels) -> None:
    record = run.visits[visit_index]
    observation = record["observation"]
    rows = run.rows.get((visit_index, phase), {})
    # Truth and coverage come from the visit, not the phase, so the Actual map never changes with it.
    truth_rows = run.rows.get((visit_index, "prior")) or run.rows.get((visit_index, "posterior")) or {}
    if truth_rows:
        truth = {o: project(r["true_xyz"], view) for o, r in truth_rows.items()}
        observed = {o: r["observed_this_visit"] for o, r in truth_rows.items()}
    else:  # initialization: the observation is the whole scene
        truth = {o["id"]: project(o["position_xyz"], view) for o in observation["observed_objects"]}
        observed = {o: True for o in truth}

    focus = [o for o in view.focus if o in run.labels or o in truth]
    show_all = st.session_state["show_all"]
    everyone = sorted(set(run.labels) | set(truth), key=object_sort_key)
    others = [o for o in everyone if o not in view.focus]
    options = focus + (others if show_all or not view.focus else [])
    if st.session_state["selected"] not in options:
        st.session_state["selected"] = None
    selected = st.session_state["selected"]

    shown = [o for o in options if o in truth or o in rows]
    labelled = set(view.focus)
    state = MapState(
        truth=truth, observed=observed, shown=shown, labelled=labelled, selected=selected,
        inspected_rooms=set(observation["inspected_room_ids"]) if visit_index in run.scored_visits else set(),
        patches=observation.get("inspected_patches", []),
    )

    left, right = st.columns(2, gap="small")
    with left:
        st.plotly_chart(
            prediction_figure(run, view, state, rows, x_range, y_range, room_labels), key="pred_map",
            on_select=partial(select_from_map, "pred_map"), selection_mode="points",
            config={"displaylogo": False},
        )
    with right:
        st.plotly_chart(
            actual_figure(run, view, state, x_range, y_range, room_labels), key="actual_map",
            on_select=partial(select_from_map, "actual_map"), selection_mode="points",
            config={"displaylogo": False},
        )

    searched = "searched patch" if run.has_patches and state.patches else "inspected room"
    miss = (f" · ⊗ predicted more than {view.miss_threshold:g} {view.units} off" if view.miss_threshold else "")
    c_legend, c_toggle = st.columns([5, 1.2], vertical_alignment="center")
    c_legend.caption(
        f"Actual: ● seen this visit · ○ hidden &nbsp;|&nbsp; Predicted: ● top-1 prediction{miss} &nbsp;|&nbsp; "
        f"<span style='color:{ACCENT}'>■</span> {searched} · ◯ selected object · click a marker to select it",
        unsafe_allow_html=True,
    )
    if view.focus:
        c_toggle.toggle("Show all objects", key="show_all",
                        help="Also draw every other object as a small grey dot and list it in the inspector.")

    render_inspector(run, view, visit_index, phase, options)


main()
