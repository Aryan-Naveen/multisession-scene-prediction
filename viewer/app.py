"""Whole-scene viewer for a saved benchmark run.

Launch:
    uv run --extra viz streamlit run viewer/app.py -- \
        --run-dir runs/a-test-42 \
        --view-config viewer/configs/homer_plus.json

The left map shows every object's top-ranked prediction and the right map the
actual scene (filled = observed this visit, hollow = hidden). Both maps share
the same fixed bounds and, when the view config provides it, the same house
geometry (room outlines, furniture footprints, optional floor-plan image).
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
    "    --run-dir runs/a-test-42 \\\n"
    "    --view-config viewer/configs/homer_plus.json"
)
SPRITE_DIR = Path(__file__).parent / "assets" / "sprites"
SPRITE_KINDS = ("couch", "bed", "table", "counter")
MAP_HEIGHT = 660
PHASES = ("prior", "posterior")
NONE_LABEL = "— none —"

# Color encodes state, not identity: 76 objects cannot each get a readable hue.
# Identity lives in hover, the inspector and prediction→truth links.
INK = "#1f2328"
INK_SOFT = "#6b7280"
SLATE = "#5b6675"  # default object
MUTED = "#b9bfc7"  # everything else while something is highlighted
ACCENT = "#d9480f"  # highlighted objects (miss chip, inspected object)
ROOM_FILL = "rgba(120,130,145,0.035)"
ROOM_FILL_INSPECTED = "rgba(37,125,224,0.10)"
ROOM_LINE = "rgba(110,118,130,0.55)"
ROOM_LINE_INSPECTED = "rgba(37,125,224,0.55)"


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
        fail(
            f"Missing required argument(s): {', '.join(missing)}. "
            "Pass them after `--` on the streamlit command line."
        )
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
    center: tuple[float, float]  # map coordinates
    size: tuple[float, float]  # map units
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
        furniture.append(
            Furniture(
                kind=kind,
                label=item.get("label", kind),
                center=(float(c[h]), float(c[v])),
                size=(float(s[h]), float(s[v])),
                rotation={None: 0, "top": 0, "right": 90, "bottom": 180, "left": 270}[side],
            )
        )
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
    labels: dict[str, str]  # object_id -> label
    day_order: list[str]
    scored_visits: list[int] = field(default_factory=list)


def build_run(visit_records: list[dict], evaluation_rows: list[dict]) -> Run:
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
    return Run(visits=visits, rows=dict(rows), labels=labels, day_order=day_order, scored_visits=scored)


def project(xyz, view: ViewConfig) -> tuple[float, float]:
    return float(xyz[view.indices[0]]), float(xyz[view.indices[1]])


def axis_bounds(visit_records: list[dict], evaluation_rows: list[dict], view: ViewConfig):
    """Fixed bounds covering every position and the house geometry, shared by both maps."""
    points = []
    for row in evaluation_rows:
        points.append(project(row["true_xyz"], view))
        points.extend(project(c["xyz"], view) for c in row["predicted_locations"])
    for record in visit_records:
        points.extend(project(o["position_xyz"], view) for o in record["observation"]["observed_objects"])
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
            # Cells are centred on multiples of grid_step; extend to the outer cell edges.
            step = view.grid_step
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


def fmt_conf(value) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def fmt_error(value, units: str) -> str:
    return "n/a" if value is None else f"{value:.2f} {units}"


def display_name(run: Run, object_id: str) -> str:
    return f"{run.labels.get(object_id, '?')} #{object_id}"


def fmt_since(minutes: float | None) -> str:
    if minutes is None:
        return "never seen"
    total = max(int(round(minutes)), 0)
    if total < 60:
        return f"{total}m"
    hours, mins = divmod(total, 60)
    if hours < 24:
        return f"{hours}h {mins:02d}m"
    days, hours = divmod(hours, 24)
    return f"{days}d {hours}h"


# --------------------------------------------------------------------------- #
# Room labels
# --------------------------------------------------------------------------- #

LABEL_CHAR_PX = 6.3  # approximate width of one 11px label character
LABEL_HEIGHT_PX = 16
NOMINAL_PLOT_PX = 700  # rough plot width, used to convert label size to map units


def room_label_text(room: Room, inspected: bool) -> str:
    return room.label + (" · <b>inspected</b>" if inspected else "")


def place_room_labels(view: ViewConfig, density_points: list[tuple[float, float]], x_range) -> dict[str, dict]:
    """Put each room label in the inside corner with the fewest markers under it.

    Density comes from every true and top-1 position in the run, so labels stay put while
    scrubbing and sit in the same place on both maps.
    """
    units_per_px = (x_range[1] - x_range[0]) / NOMINAL_PLOT_PX
    placements = {}
    for room in view.rooms:
        xs = [p[0] for p in room.polygon]
        ys = [p[1] for p in room.polygon]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        # Size for the longer, inspected variant so the label never outgrows its slot.
        chars = len(room.label) + len(" · inspected")
        w = chars * LABEL_CHAR_PX * units_per_px
        h = LABEL_HEIGHT_PX * units_per_px
        visual_top, visual_bottom = (y0, y1) if view.reverse_vertical_axis else (y1, y0)
        step = -1 if not view.reverse_vertical_axis else 1  # direction from the top edge into the room
        corners = []
        for vert, y_edge in (("top", visual_top), ("bottom", visual_bottom)):
            inward = step if vert == "top" else -step
            ylo, yhi = sorted((y_edge, y_edge + inward * h))
            for horiz in ("left", "right"):
                xlo, xhi = (x0, x0 + w) if horiz == "left" else (x1 - w, x1)
                count = sum(1 for px, py in density_points if xlo <= px <= xhi and ylo <= py <= yhi)
                corners.append((count, vert, horiz, y_edge))
        count, vert, horiz, y_edge = min(corners, key=lambda c: c[0])  # stable: ties keep top-left
        placements[room.id] = dict(
            x=x0 if horiz == "left" else x1, y=y_edge,
            xanchor=horiz, yanchor=vert,
            xshift=4 if horiz == "left" else -4, yshift=-3 if vert == "top" else 3,
        )
    return placements


def run_density(evaluation_rows: list[dict], view: ViewConfig) -> list[tuple[float, float]]:
    """Every true and top-1 position in the run (deduplicated), for label placement."""
    points = set()
    for row in evaluation_rows:
        points.add(tuple(round(v, 2) for v in project(row["true_xyz"], view)))
        if row["predicted_locations"]:
            points.add(tuple(round(v, 2) for v in project(row["predicted_locations"][0]["xyz"], view)))
    return sorted(points)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #


@dataclass
class MapState:
    """Everything both maps need for one visit/phase after filtering."""

    rows: dict[str, dict]
    shown: list[str]
    highlighted: set[str]
    focus: str | None
    inspected_rooms: set[str]
    all_links: bool
    fallback_observed: list[dict]
    room_labels: dict[str, dict]


def base_figure(title: str, view: ViewConfig, x_range, y_range, state: MapState) -> go.Figure:
    fig = go.Figure()
    y_lo, y_hi = y_range
    axis_common = dict(
        zeroline=False, showline=True, linecolor="#c4c8ce", mirror=True, constrain="domain",
        tickfont=dict(color=INK_SOFT, size=11), title_font=dict(color=INK_SOFT, size=12),
    )
    if view.show_grid:
        grid = dict(
            showgrid=False, dtick=view.grid_step, tick0=0,
            minor=dict(showgrid=True, tick0=view.grid_step / 2, dtick=view.grid_step, gridcolor="#dcdfe3"),
        )
    else:
        grid = dict(showgrid=not view.has_geometry, gridcolor="#f0f1f3")
    fig.update_layout(
        title=dict(text=title, x=0.01, font=dict(size=14, color=INK)),
        height=MAP_HEIGHT,
        margin=dict(l=56, r=10, t=36, b=46),
        showlegend=False,
        hovermode="closest",
        hoverlabel=dict(bgcolor="white", font=dict(color=INK, size=12), bordercolor="#c4c8ce", align="left"),
        plot_bgcolor="white",
        paper_bgcolor="white",  # a light card in light and dark Streamlit themes
        xaxis=dict(title=f"{view.axis_labels[0]} ({view.units})", range=list(x_range), **axis_common, **grid),
        yaxis=dict(
            title=f"{view.axis_labels[1]} ({view.units})",
            range=[y_hi, y_lo] if view.reverse_vertical_axis else [y_lo, y_hi],
            scaleanchor="x", scaleratio=1, **axis_common, **grid,
        ),
        uirevision="map",  # keep zoom/pan while scrubbing
    )
    add_house(fig, view, state.inspected_rooms, state.room_labels)
    return fig


def add_house(fig: go.Figure, view: ViewConfig, inspected_rooms: set[str], room_labels: dict[str, dict]) -> None:
    """Identical layout on both maps: floor plan, room outlines, furniture sprites."""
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
            xanchor="center", yanchor="middle", sizing="stretch", layer="below", opacity=0.95,
        ))
    if images:
        fig.update_layout(images=images)

    for room in view.rooms:
        inspected = room.id in inspected_rooms
        path = "M " + " L ".join(f"{x},{y}" for x, y in room.polygon) + " Z"
        fig.add_shape(
            type="path", path=path, layer="below",
            fillcolor=ROOM_FILL_INSPECTED if inspected else ROOM_FILL,
            # Thin dotted outlines; solid walls only come from a registered floor plan.
            line=dict(color=ROOM_LINE_INSPECTED if inspected else ROOM_LINE, width=1, dash="dot"),
        )
        fig.add_annotation(
            **room_labels[room.id], xref="x", yref="y", text=room_label_text(room, inspected), showarrow=False,
            font=dict(size=11, color="#2f6fbf" if inspected else INK_SOFT),
        )
    if view.rooms or view.furniture:
        fig.add_annotation(
            text="Room outlines and furniture footprints are schematic (bounding boxes)",
            xref="paper", yref="paper", x=0.005, y=0.005, xanchor="left", yanchor="bottom",
            showarrow=False, font=dict(size=10, color=INK_SOFT), bgcolor="rgba(255,255,255,0.8)",
        )


def empty_message(fig: go.Figure, text: str) -> None:
    fig.add_annotation(
        text=text, xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
        font=dict(size=14, color=INK_SOFT), bgcolor="rgba(255,255,255,0.85)",
    )


def add_links(fig: go.Figure, state: MapState, view: ViewConfig) -> dict:
    """Predicted map only: top-1 prediction → true position, ending in a hollow marker.

    Highlighted objects get accent links; with "Links for all shown" every other object gets a
    faint grey one. When one object is in focus, the other highlighted links step back.
    """
    styles = {
        "faint": dict(color="rgba(91,102,117,0.35)", width=1, dash="dot"),
        "hot": dict(color=tint(ACCENT, 0.45 if state.focus else 1.0), width=1.6),
        "focus": dict(color=ACCENT, width=2.8),
    }
    lines = {k: ([], []) for k in styles}
    ends = {k: ([], [], []) for k in ("hot", "focus")}
    for object_id in state.shown:
        row = state.rows[object_id]
        kind = "focus" if object_id == state.focus else ("hot" if object_id in state.highlighted else "faint")
        if not row["predicted_locations"] or (kind == "faint" and not state.all_links):
            continue
        px, py = project(row["predicted_locations"][0]["xyz"], view)
        tx, ty = project(row["true_xyz"], view)
        xs, ys = lines[kind]
        xs += [px, tx, None]
        ys += [py, ty, None]
        if kind in ends:
            ends[kind][0].append(tx)
            ends[kind][1].append(ty)
            ends[kind][2].append(object_id)
    for kind in ("faint", "hot", "focus"):
        xs, ys = lines[kind]
        if xs:
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", hoverinfo="skip", line=styles[kind]))
    return ends


def add_link_ends(fig: go.Figure, run: Run, view: ViewConfig, state: MapState, ends) -> None:
    """Hollow endpoints at the true positions of linked objects (drawn above the glyphs)."""
    for kind, size, width in (("hot", 10, 2), ("focus", 13, 2.6)):
        xs, ys, ids = ends[kind]
        if not xs:
            continue
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="markers",
            marker=dict(
                symbol="circle", size=size, color="white",
                line=dict(color=tint(ACCENT, 0.6) if kind == "hot" and state.focus else ACCENT, width=width),
            ),
            hovertext=[
                f"<b>{display_name(run, o)}</b><br>Actual position · top-1 error "
                f"{fmt_error(state.rows[o]['pred_xyz_error'], view.units)}"
                for o in ids
            ],
            hovertemplate="%{hovertext}<extra></extra>",
        ))


def member_line(run: Run, view: ViewConfig, state: MapState, object_id: str, observed: bool | None) -> str:
    row = state.rows.get(object_id)
    star = "★ " if object_id in state.highlighted else ""
    parts = [f"{star}<b>{display_name(run, object_id)}</b>"]
    if observed is not None:
        parts.append("observed" if observed else "hidden")
    if row is not None:
        if row["predicted_locations"]:
            parts.append(f"conf {fmt_conf(row['predicted_locations'][0].get('confidence'))}")
        else:
            parts.append("abstained")
        parts.append(f"err {fmt_error(row['pred_xyz_error'], view.units)}")
    return " · ".join(parts)


def add_glyphs(fig, run, view, state, points: dict[str, tuple[float, float]], observed: dict[str, bool] | None):
    """Plot objects, merging those at the same projected position into one count badge.

    Badges sit at the members' exact (shared) coordinates. Fill shows observation status:
    filled = all observed, hollow = all hidden, half-tone = mixed. Prediction markers
    (observed=None) are always filled. A stack where only some members are highlighted
    reads "k/n" with an accent ring and a neutral fill, so the whole stack isn't painted
    as a miss.
    """
    groups: dict[tuple[float, float], list[str]] = defaultdict(list)
    for object_id, (x, y) in points.items():
        groups[(round(x, 3), round(y, 3))].append(object_id)

    neutral = MUTED if state.highlighted else SLATE
    glyphs = []
    for members in groups.values():
        x, y = points[members[0]]
        n = len(members)
        hot = sum(1 for o in members if o in state.highlighted)
        fill_color = ACCENT if hot == n else neutral
        ring_color = ACCENT if hot else neutral
        if observed is None:
            fill_state = "filled"
        else:
            seen = [observed[o] for o in members]
            fill_state = "filled" if all(seen) else ("hollow" if not any(seen) else "mixed")
        fill = {"filled": fill_color, "hollow": "white", "mixed": tint(fill_color, 0.35)}[fill_state]
        if fill_state == "filled":
            ring_width = 2.5 if 0 < hot < n else 1
            ring = ring_color if 0 < hot < n else "white"
        else:
            ring_width, ring = 2, ring_color
        if n == 1:
            text, size = "", 11
        elif 0 < hot < n:
            text, size = f"{hot}/{n}", 25
        else:
            text, size = str(n), 19
        text_color = "white" if fill_state == "filled" and (hot == n or not state.highlighted) else INK

        members = sorted(members, key=lambda o: (o not in state.highlighted, run.labels.get(o, "~")))
        header = (
            f"<b>{n} objects here</b>" + (f" · {hot} highlighted" if hot else "") + "<br>" if n > 1 else ""
        )
        hover = header + "<br>".join(
            member_line(run, view, state, o, None if observed is None else observed[o]) for o in members[:14]
        )
        if n > 14:
            hover += f"<br>… {n - 14} more"
        glyphs.append(dict(
            hot=hot, x=x, y=y, text=text, size=size + (2 if hot else 0), fill=fill, ring=ring,
            ring_width=ring_width, text_color=text_color, hover=hover,
        ))

    glyphs.sort(key=lambda g: g["hot"] > 0)  # highlighted drawn last (on top)
    fig.add_trace(go.Scatter(
        x=[g["x"] for g in glyphs],
        y=[g["y"] for g in glyphs],
        mode="markers+text",
        text=[g["text"] for g in glyphs],
        textposition="middle center",
        textfont=dict(size=10, color=[g["text_color"] for g in glyphs]),
        marker=dict(
            symbol="circle",
            size=[g["size"] for g in glyphs],
            color=[g["fill"] for g in glyphs],
            line=dict(color=[g["ring"] for g in glyphs], width=[g["ring_width"] for g in glyphs]),
            opacity=[1.0 if g["hot"] or not state.highlighted else 0.75 for g in glyphs],
        ),
        hovertext=[g["hover"] for g in glyphs],
        hovertemplate="%{hovertext}<extra></extra>",
    ))


def add_focus_callout(fig: go.Figure, x: float, y: float, text: str) -> None:
    """A large ring plus a named callout, so the selected object is easy to find."""
    fig.add_trace(go.Scatter(
        x=[x], y=[y], mode="markers", hoverinfo="skip",
        marker=dict(size=30, symbol="circle-open", color=ACCENT, line=dict(width=2.5)),
    ))
    fig.add_annotation(
        x=x, y=y, xref="x", yref="y", text=f"<b>{text}</b>", showarrow=True,
        arrowhead=0, arrowwidth=1.5, arrowcolor=ACCENT, ax=46, ay=-42, standoff=15,
        font=dict(size=12, color=INK), bgcolor="white", bordercolor=ACCENT, borderwidth=1.5, borderpad=3,
    )


def prediction_figure(run, view, state: MapState, x_range, y_range, phase: str) -> go.Figure:
    fig = base_figure(f"Predicted · top-1 · {phase}", view, x_range, y_range, state)
    if not state.rows:
        empty_message(fig, "Initialization visit: no predictions are scored")
        return fig
    predicted = [o for o in state.shown if state.rows[o]["predicted_locations"]]
    if not predicted:
        empty_message(fig, "No objects match the filters" if not state.shown else "All shown objects abstained")
        return fig
    ends = add_links(fig, state, view)
    points = {o: project(state.rows[o]["predicted_locations"][0]["xyz"], view) for o in predicted}
    add_glyphs(fig, run, view, state, points, observed=None)
    add_link_ends(fig, run, view, state, ends)

    focus = state.focus
    if focus is not None and focus in state.rows:
        candidates = state.rows[focus]["predicted_locations"]
        if candidates:
            fig.add_trace(go.Scatter(
                x=[project(c["xyz"], view)[0] for c in candidates],
                y=[project(c["xyz"], view)[1] for c in candidates],
                mode="markers+text",
                text=[str(r) for r in range(1, len(candidates) + 1)],
                textposition="top right",
                textfont=dict(size=12, color=ACCENT),
                marker=dict(
                    size=[max(22 - 3 * i, 12) for i in range(len(candidates))],
                    symbol="diamond-open", color=ACCENT, line=dict(width=2),
                ),
                hovertext=[
                    f"<b>{display_name(run, focus)}</b><br>Rank {r} of {len(candidates)} · "
                    f"conf {fmt_conf(c.get('confidence'))}"
                    for r, c in enumerate(candidates, start=1)
                ],
                hovertemplate="%{hovertext}<extra></extra>",
            ))
            fx, fy = project(candidates[0]["xyz"], view)
            add_focus_callout(fig, fx, fy, f"{display_name(run, focus)} · predicted")
    return fig


def actual_figure(run, view, state: MapState, x_range, y_range) -> go.Figure:
    fig = base_figure("Actual scene", view, x_range, y_range, state)
    if state.rows:
        points = {o: project(state.rows[o]["true_xyz"], view) for o in state.shown}
        observed = {o: state.rows[o]["observed_this_visit"] for o in state.shown}
    else:
        # Initialization visit: only the observed objects have known positions.
        points = {o["id"]: project(o["position_xyz"], view) for o in state.fallback_observed if o["id"] in state.shown}
        observed = {o: True for o in points}
    if not points:
        empty_message(fig, "No objects match the filters")
        return fig
    add_glyphs(fig, run, view, state, points, observed)  # no error lines here: those live on the Predicted map
    if state.focus is not None and state.focus in points:
        fx, fy = points[state.focus]
        add_focus_callout(fig, fx, fy, f"{display_name(run, state.focus)} · actual")
    return fig


# --------------------------------------------------------------------------- #
# Metrics tab
# --------------------------------------------------------------------------- #

# Color encodes the model: slate for this run's model, muted teal and rust reserved for
# baselines added later. Line style encodes the movement metric; F1 is slightly heavier.
TEAL = "#4a8f8b"
RUST = "#b0623f"
MODEL_PALETTE = (SLATE, TEAL, RUST)
MOVEMENT_METRICS = (
    # key, label, dash, width
    ("precision", "Precision", "dash", 1.6),
    ("recall", "Recall", "dot", 1.8),
    ("f1", "F1", "solid", 2.4),
)
SELECTION_LINE = "#9aa1a9"
DAY_LINE = "#e6e9ec"
GRID = "#f1f3f5"
MISSING_TICK = "#b9bfc7"
PLOT_HEIGHT = 170  # plot-area height, identical for all three charts
MARGIN = dict(l=64, r=18, t=8)  # fixed so the plot areas line up exactly
BOTTOM_AXIS_SPACE = 70  # visit ticks, day labels and axis title, bottom chart only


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
    """Thresholds the benchmark scores with, read from its own `summarize_visits` signature.

    The run export does not record them; `run_benchmark` never overrides `hit_radius_m`, and
    `move_threshold_m` only changes through `scene-bench --move-threshold`.
    """
    try:
        import inspect

        from scene_bench.evaluation.metrics import summarize_visits
    except ImportError:
        return None
    params = inspect.signature(summarize_visits).parameters
    return {name: params[name].default for name in ("move_threshold_m", "hit_radius_m", "ks")}


def run_model_label() -> tuple[str, str]:
    """(label, provenance). The export does not name the model; the benchmark registry may pin it down."""
    try:
        from scene_bench.benchmark import MODELS
    except ImportError:
        return "This run", "the run export does not record which model produced it"
    if len(MODELS) == 1:
        name = next(iter(MODELS))
        return name.replace("-", " ").title(), f"the only model in the benchmark registry (`{name}`)"
    return "This run", "the run export does not record which model produced it"


def swatch(color: str, dash: str = "solid", width: float = 2, muted: bool = False) -> str:
    style = {"solid": "solid", "dash": "dashed", "dot": "dotted"}[dash]
    return (
        f"<span style='display:inline-block;width:24px;border-top:{max(width, 1.5):.1f}px {style} {color};"
        f"vertical-align:middle;margin-right:5px;opacity:{0.45 if muted else 1}'></span>"
    )


def legend_html(items: list[dict]) -> str:
    """Inline legend; series undefined throughout the run read e.g. "Precision — no predicted moves"."""
    parts = []
    for item in items:
        if item.get("absent"):
            parts.append(
                f"<span style='white-space:nowrap;color:{INK_SOFT}'>{swatch(item['color'], item['dash'], item['width'], True)}"
                f"{item['label']} — {item['absent']}</span>"
            )
        else:
            parts.append(
                f"<span style='white-space:nowrap'>{swatch(item['color'], item['dash'], item['width'])}{item['label']}</span>"
            )
    return "<span style='font-size:0.88rem'>" + " &nbsp;&nbsp; ".join(parts) + "</span>"


def select_visit_from_chart(chart_key: str) -> None:
    points = st.session_state[chart_key]["selection"]["points"]
    if points:
        st.session_state["visit"] = int(round(points[0]["x"]))


def metric_figure(series: list[dict], *, visits: list[int], selected: int | None,
                  day_spans: list[tuple[int, int, int]], rate: bool, units: str, bottom: bool,
                  where: dict[int, str]) -> go.Figure:
    """One aligned chart. Undefined values break the line and get a muted tick below the zero line."""
    fig = go.Figure()
    values = [v for s in series for v in s["y"] if v is not None]
    top = 1.0 if rate else (max(values, default=0) or 1.0)
    floor = -0.14 * top  # strip below the plot for missing-value ticks
    y_range = [floor, top * 1.06]

    for s in series:
        if all(v is None for v in s["y"]):
            continue  # explained in the legend instead
        fig.add_trace(go.Scatter(
            x=visits, y=s["y"], mode="lines+markers", connectgaps=False, name=s["label"],
            line=dict(color=s["color"], width=s["width"], dash=s["dash"]),
            # Invisible, generous hit targets keep hover and click-to-visit without drawing markers.
            marker=dict(size=14, color=s["color"], opacity=0),
            selected=dict(marker=dict(opacity=0)), unselected=dict(marker=dict(opacity=0)),
            hovertext=s["hover"], hovertemplate="%{hovertext}<extra></extra>",
        ))
        # A value with undefined neighbors on both sides has no segment to draw; give it a small dot so
        # an isolated 0 still reads as a value, not as a gap.
        ys = s["y"]
        lone = [
            i for i, v in enumerate(ys)
            if v is not None and (i == 0 or ys[i - 1] is None) and (i == len(ys) - 1 or ys[i + 1] is None)
        ]
        if lone:
            fig.add_trace(go.Scatter(
                x=[visits[i] for i in lone], y=[ys[i] for i in lone], mode="markers",
                marker=dict(size=5, color=s["color"]),
                selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),
                hovertext=[s["hover"][i] for i in lone], hovertemplate="%{hovertext}<extra></extra>",
            ))

    # Missing-value ticks: visits where a series that is defined elsewhere has no value.
    partial = [s for s in series if any(v is None for v in s["y"]) and any(v is not None for v in s["y"])]
    tick_x, tick_text = [], []
    for i, visit in enumerate(visits):
        gaps = [f"{s['label']} ({s['reasons'][i]})" for s in partial if s["y"][i] is None]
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
                text=f"day {day_number}", font=dict(size=10, color=INK_SOFT),
            )
    if rate:
        y_ticks = dict(tickvals=[0, 0.25, 0.5, 0.75, 1], tickformat=".0%")
    else:
        y_ticks = dict(nticks=4, rangemode="normal", ticksuffix=f" {units}", tickformat="~g")
    fig.update_layout(
        height=PLOT_HEIGHT + MARGIN["t"] + bottom_margin,
        margin=dict(**MARGIN, b=bottom_margin),
        showlegend=False,
        plot_bgcolor="white", paper_bgcolor="white",
        hovermode="closest",
        hoverlabel=dict(bgcolor="white", font=dict(color=INK, size=12), bordercolor="#c4c8ce", align="left"),
        clickmode="event+select",
        dragmode=False,
        xaxis=dict(
            range=[visits[0] - 0.8, visits[-1] + 0.8], dtick=5, tick0=0, showgrid=False, zeroline=False,
            showline=bottom, linecolor="#c4c8ce", showticklabels=bottom, ticks="outside" if bottom else "",
            ticklen=3, tickcolor="#c4c8ce", tickfont=dict(color=INK_SOFT, size=11), automargin=False,
            title=dict(text="Visit (global index)" if bottom else "", font=dict(size=11, color=INK_SOFT), standoff=26),
        ),
        yaxis=dict(
            range=y_range, gridcolor=GRID, gridwidth=1, zeroline=False, showline=False,
            tickfont=dict(color=INK_SOFT, size=11), automargin=False, **y_ticks,
        ),
    )
    return fig


def render_metrics(run: Run, view: ViewConfig, run_dir: Path, visit_index: int) -> None:
    try:
        summaries = sorted(load_summaries(str(run_dir.resolve())), key=lambda s: s["visit_index"])
    except SummariesUnavailable as exc:
        st.warning(f"Metrics are unavailable: {exc} The Scene tab still works.")
        return
    summaries = [s for s in summaries if s["visit_index"] in run.scored_visits]  # never the init visit
    if not summaries:
        st.info("This run has no scored visits to chart.")
        return

    visits = [s["visit_index"] for s in summaries]
    ks = sorted({int(k) for s in summaries for p in PHASES for k in s[p]["all_objects"]["hit_at_k"]})
    day_spans: list[tuple[int, int, int]] = []  # (day number, first visit, last visit)
    for s in summaries:
        number = run.day_order.index(s["day_id"]) + 1
        if day_spans and day_spans[-1][0] == number:
            day_spans[-1] = (number, day_spans[-1][1], s["visit_index"])
        else:
            day_spans.append((number, s["visit_index"], s["visit_index"]))
    where = {
        s["visit_index"]: f"Visit {s['visit_index']} · day {run.day_order.index(s['day_id']) + 1}/"
        f"{len(run.day_order)} ({s['day_id']})"
        for s in summaries
    }
    selected = visit_index if visit_index in visits else None
    defaults = benchmark_metric_defaults()
    model_label, model_source = run_model_label()
    # One run per tab for now; more baselines become more entries here, each with the next palette color.
    models = [(model_label, MODEL_PALETTE[0], summaries)]

    # ---- Header ---------------------------------------------------------------- #
    st.session_state.setdefault("metrics_phase", "prior")
    c_sel, c_phase, c_open = st.columns([4.6, 1.6, 1.4], vertical_alignment="center")
    with c_sel:
        st.markdown(
            (f"**Visit {visit_index}** selected" if selected is not None
             else f"**Visit {visit_index}** is the initialization visit and is not scored")
            + f" <span style='color:{INK_SOFT}'>· click a line to select a visit · per-visit values, unsmoothed</span>",
            unsafe_allow_html=True,
        )
    with c_phase:
        phase = st.segmented_control(
            "Phase", options=PHASES, required=True, format_func=str.capitalize, key="metrics_phase",
            label_visibility="collapsed",
        )
    with c_open:
        st.button(
            f"Open visit {visit_index} in Scene", width="stretch",
            on_click=lambda: st.session_state.update(tab="Scene"),
        )

    radius = f"{defaults['hit_radius_m']:g} {view.units}" if defaults else "the benchmark's hit radius"
    with st.expander("Metric definitions and thresholds"):
        thresholds = (
            f"- **Thresholds:** move threshold {defaults['move_threshold_m']:g} {view.units}, hit radius "
            f"{radius}. These are the benchmark's `summarize_visits` defaults; the run export does not "
            "record them, and `run_benchmark` never overrides the hit radius."
            if defaults else "- **Thresholds:** the benchmark's defaults could not be imported."
        )
        st.markdown(
            f"""{thresholds}
- **Model:** {model_label}, {model_source}. Its lines are slate; teal and rust are reserved for added baselines.
- **Movement detection:** an object *moved* if its true position is more than the move threshold from where it
  was last seen before the visit; the model *predicts a move* if its top-1 candidate is that far from the
  last-seen position. Precision = tp / (tp + fp), recall = tp / (tp + fn), F1 = 2tp / (2tp + fp + fn).
- **Median top-1 XYZ error:** median distance from the top-ranked candidate to the true position, in {view.units}.
- **Hit@K:** share of objects with any of the top K candidates within {radius} of the true position.
- **Movers** are the objects that actually moved by the definition above.
- **Prior** scores every object before the visit. **Posterior** scores only objects *not observed* this visit,
  since an observed object can simply be copied.
- **Undefined values** (an empty denominator, e.g. precision with no predicted moves) break the line and get a
  muted tick under the chart; hover the tick for the reason. A value of 0 is drawn on the 0% gridline, as a line,
  or as a small dot when both neighbouring visits are undefined.
- Values are plotted exactly as saved in `summaries.json`, from `scene_bench/evaluation/metrics.py`."""
        )

    def chart(name: str, fig: go.Figure) -> None:
        key = f"metric::{name}::{visit_index}::{phase}"  # fresh widget per visit, so old clicks don't linger
        st.plotly_chart(
            fig, key=key, on_select=partial(select_visit_from_chart, key), selection_mode="points",
            config={"displaylogo": False, "displayModeBar": False},
        )

    def title_row(title: str, legend: str, controls: int = 0):
        cols = st.columns([5.2] + [1.25] * controls, vertical_alignment="bottom") if controls else [st.container()]
        cols[0].markdown(f"**{title}** &nbsp;&nbsp; {legend}", unsafe_allow_html=True)
        return cols[1:]

    pct = lambda v: f"{v:.1%}"  # noqa: E731
    noun = lambda subset: "movers" if subset == "movers" else "objects"  # noqa: E731

    def location_reason(s: dict, subset: str) -> str:
        return f"no {noun(subset)} scored" if s[phase][subset]["num_scored"] == 0 else "no saved errors"

    # ---- 1. Movement detection --------------------------------------------------- #
    movement_reason = {
        "precision": lambda c: "no predicted moves",
        "recall": lambda c: "no actual movers",
        "f1": lambda c: "no predicted or actual moves",
    }
    series, legend = [], []
    for label_model, color, model_summaries in models:
        for metric, label, dash, width in MOVEMENT_METRICS:
            ys = [s[phase]["movement"][metric] for s in model_summaries]
            c = [s[phase]["movement"]["counts"] for s in model_summaries]
            name = label if len(models) == 1 else f"{label_model} {label}"
            series.append(dict(
                label=name, color=color, dash=dash, width=width, y=ys,
                reasons=[movement_reason[metric](ci) for ci in c],
                hover=[
                    f"<b>{label_model} · {label}</b><br>{where[s['visit_index']]}<br>"
                    f"{label} = {'undefined' if v is None else pct(v)}<br>tp {ci['tp']} · fp {ci['fp']} · fn {ci['fn']}"
                    for s, v, ci in zip(model_summaries, ys, c)
                ],
            ))
            absent = movement_reason[metric](None) if all(v is None for v in ys) else None
            legend.append(dict(label=name, color=color, dash=dash, width=width, absent=absent))
    title_row("Movement detection", legend_html(legend))
    chart("movement", metric_figure(series, visits=visits, selected=selected, day_spans=day_spans, rate=True,
                                    units=view.units, bottom=False, where=where))

    # ---- 2. Location error ----------------------------------------------------------- #
    def model_legend(series_list):
        return legend_html([
            dict(label=s["label"], color=s["color"], dash="solid", width=2.2,
                 absent=s["reasons"][0] if all(v is None for v in s["y"]) else None)
            for s in series_list
        ])

    st.session_state.setdefault("err_subset", "all_objects")
    series = []
    for label_model, color, model_summaries in models:
        subset = st.session_state["err_subset"]
        ys = [s[phase][subset]["median_xyz_error"] for s in model_summaries]
        series.append(dict(
            label=label_model, color=color, dash="solid", width=2.2, y=ys,
            reasons=[location_reason(s, subset) for s in model_summaries],
            hover=[
                f"<b>{label_model} · median top-1 error</b><br>{where[s['visit_index']]}<br>"
                f"{'undefined' if v is None else f'{v:.2f} {view.units}'}<br>"
                f"{s[phase][subset]['num_scored']} {noun(subset)} scored"
                for s, v in zip(model_summaries, ys)
            ],
        ))
    (c_err,) = title_row(f"Median top-1 XYZ error ({view.units})", model_legend(series), controls=1)
    with c_err:
        st.segmented_control(
            "Objects", options=("all_objects", "movers"), required=True, key="err_subset",
            format_func=lambda o: "All" if o == "all_objects" else "Movers", label_visibility="collapsed",
        )
    chart("error", metric_figure(series, visits=visits, selected=selected, day_spans=day_spans, rate=False,
                                 units=view.units, bottom=False, where=where))

    # ---- 3. Hit@K ------------------------------------------------------------------------ #
    st.session_state.setdefault("hit_subset", "all_objects")
    st.session_state.setdefault("hit_k", ks[0])
    if st.session_state["hit_k"] not in ks:
        st.session_state["hit_k"] = ks[0]
    k, subset = st.session_state["hit_k"], st.session_state["hit_subset"]
    series = []
    for label_model, color, model_summaries in models:
        ys = [s[phase][subset]["hit_at_k"].get(str(k)) for s in model_summaries]
        series.append(dict(
            label=label_model, color=color, dash="solid", width=2.2, y=ys,
            reasons=[f"no {noun(subset)} scored" for _ in model_summaries],
            hover=[
                f"<b>{label_model} · Hit@{k}</b><br>{where[s['visit_index']]}<br>"
                f"Hit@{k} = {'undefined' if v is None else pct(v)}<br>"
                f"{s[phase][subset]['num_scored']} {noun(subset)} scored"
                for s, v in zip(model_summaries, ys)
            ],
        ))
    c_k, c_hit = title_row(f"Hit@{k} within {radius}", model_legend(series), controls=2)
    with c_k:
        st.segmented_control(
            "K", options=ks, required=True, key="hit_k", format_func=lambda v: f"K={v}",
            label_visibility="collapsed",
        )
    with c_hit:
        st.segmented_control(
            "Objects", options=("all_objects", "movers"), required=True, key="hit_subset",
            format_func=lambda o: "All" if o == "all_objects" else "Movers", label_visibility="collapsed",
        )
    chart("hit", metric_figure(series, visits=visits, selected=selected, day_spans=day_spans, rate=True,
                               units=view.units, bottom=True, where=where))


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #


def toggle_chip() -> None:
    st.session_state["miss_chip"] = not st.session_state["miss_chip"]


def select_miss(list_key: str, names: list[str]) -> None:
    """Miss-list click → inspected object (clicking the selected row again clears it)."""
    selection = st.session_state[list_key]["selection"]["rows"]
    st.session_state["focus_name"] = names[selection[0]] if selection else NONE_LABEL


def miss_list(run: Run, view: ViewConfig, rows: dict[str, dict], misses: set[str], before: dict,
              focus: str | None, list_key_suffix: str) -> None:
    """Compact, clickable list of hidden misses, largest top-1 error first."""
    ordered = sorted(misses, key=lambda o: (-rows[o]["pred_xyz_error"], object_sort_key(o)))
    st.markdown(
        f"**Hidden misses · {len(ordered)}** <span style='color:{INK_SOFT}'>· click a row</span>",
        unsafe_allow_html=True,
    )
    if not ordered:
        st.caption("No hidden object misses by the threshold at this visit.")
        return
    now = before["time_minutes"]
    table = []
    for o in ordered:
        seen = before["last_seen"].get(o)
        table.append({
            "Object": display_name(run, o),
            f"Error ({view.units})": rows[o]["pred_xyz_error"],
            "Last seen": fmt_since(None if seen is None else now - seen["observed_at_minutes"]) + (
                "" if seen is None else " ago"
            ),
        })
    names = [r["Object"] for r in table]
    # The key carries the current focus, so the highlighted row always matches the inspector.
    key = f"miss_list::{list_key_suffix}::{focus}"
    st.dataframe(
        table, key=key, hide_index=True, width="stretch",
        height=min(38 + 35 * len(table), MAP_HEIGHT - 40),
        on_select=partial(select_miss, key, names), selection_mode="single-row",
        selection_default={"selection": {"rows": [names.index(display_name(run, focus))]}}
        if focus in misses else None,
        column_config={
            "Object": st.column_config.TextColumn(),
            f"Error ({view.units})": st.column_config.NumberColumn(format="%.2f", width="small"),
            "Last seen": st.column_config.TextColumn(width="small"),
        },
    )


def main() -> None:
    st.set_page_config(page_title="Scene viewer", layout="wide")
    st.markdown(
        "<style>.block-container{padding-top:1.1rem;padding-bottom:0.5rem}"
        "div[data-testid='stCaptionContainer']{margin-top:-0.4rem}</style>",
        unsafe_allow_html=True,
    )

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

    run = build_run(visit_records, evaluation_rows)
    x_range, y_range = axis_bounds(visit_records, evaluation_rows, view)
    room_labels = place_room_labels(view, run_density(evaluation_rows, view), x_range) if view.rooms else {}
    visit_indices = sorted(run.visits)
    scored = set(run.scored_visits)

    # Widgets below the maps are read here first, so their state needs defaults up front.
    st.session_state.setdefault("visit", visit_indices[0])
    st.session_state.setdefault("hidden_only", False)
    st.session_state.setdefault("min_error", 0.0)
    st.session_state.setdefault("all_links", False)
    st.session_state.setdefault("miss_chip", False)
    st.session_state.setdefault("focus_name", NONE_LABEL)
    st.session_state.setdefault("phase", "prior")
    st.session_state.setdefault("tab", "Scene")

    # ---- Shared visit selector (drives both tabs) --------------------------- #
    c_visit, c_jump = st.columns([7, 1.6], vertical_alignment="bottom")
    with c_visit:
        visit_index = st.select_slider(
            "Visit", options=visit_indices, key="visit",
            format_func=lambda i: f"{i} · init" if i not in scored else str(i),
        )
    with c_jump:
        first_scored = run.scored_visits[0] if run.scored_visits else None
        st.button(
            "Jump to first scored visit", width="stretch",
            disabled=first_scored is None or visit_index == first_scored,
            on_click=lambda: st.session_state.update(visit=first_scored),
        )

    scene_tab, metrics_tab = st.tabs(["Scene", "Metrics"], key="tab", on_change="rerun")
    with metrics_tab:
        render_metrics(run, view, run_dir, visit_index)
    with scene_tab:
        render_scene(run, view, visit_index, scored, x_range, y_range, room_labels)


def render_scene(run: Run, view: ViewConfig, visit_index: int, scored: set[int], x_range, y_range,
                 room_labels: dict[str, dict]) -> None:
    record = run.visits[visit_index]
    phase = st.session_state["phase"]
    rows = run.rows.get((visit_index, phase), {})
    hidden_only = st.session_state["hidden_only"]
    min_error = st.session_state["min_error"]

    # ---- Filtering (applies to both maps) ---------------------------------- #
    if rows:
        candidates = sorted(rows, key=object_sort_key)

        def keep(object_id: str) -> bool:
            row = rows[object_id]
            if hidden_only and row["observed_this_visit"]:
                return False
            if min_error > 0 and (row["pred_xyz_error"] is None or row["pred_xyz_error"] < min_error):
                return False
            return True
    else:
        candidates = sorted({o["id"] for o in record["observation"]["observed_objects"]}, key=object_sort_key)

        def keep(object_id: str) -> bool:
            # Without rows every known object is observed and has no error.
            return not hidden_only and min_error <= 0
    shown = [o for o in candidates if keep(o)]

    # Hidden misses: hidden this visit and saved top-1 error at or above the configured threshold.
    misses = set()
    if view.miss_threshold is not None and rows:
        misses = {
            o for o in shown
            if not rows[o]["observed_this_visit"]
            and rows[o]["pred_xyz_error"] is not None
            and rows[o]["pred_xyz_error"] >= view.miss_threshold
        }

    by_name = {display_name(run, o): o for o in shown}
    if st.session_state["focus_name"] not in by_name:
        st.session_state["focus_name"] = NONE_LABEL
    focus = by_name.get(st.session_state["focus_name"])

    highlighted = set(misses) if st.session_state["miss_chip"] else set()
    if focus is not None:
        highlighted.add(focus)

    # ---- Visit summary + miss chip ----------------------------------------- #
    before = record["before"]
    day_id = before["day_id"]
    rooms = record["observation"]["inspected_room_ids"]
    c_chip, c_phase, c_info = st.columns([1.6, 1.5, 6], vertical_alignment="center")
    with c_phase:
        st.segmented_control(
            "Phase", options=PHASES, required=True, format_func=str.capitalize, key="phase",
            label_visibility="collapsed",
        )
    with c_chip:
        if view.miss_threshold is not None:
            active = st.session_state["miss_chip"]
            st.button(
                f"{'✓ ' if active else ''}Hidden misses ≥ {view.miss_threshold:g} {view.units} · {len(misses)}",
                key="miss_chip_button", type="primary" if active else "secondary", width="stretch",
                on_click=toggle_chip, disabled=not rows,
                help="Highlight objects hidden this visit whose saved top-1 error is at least the "
                "threshold, link their predictions to the truth, and list them beside the maps.",
            )
    with c_info:
        visit_label = (
            f"**Visit {visit_index}** at {fmt_clock(before['time_of_day_minutes'])}"
            if visit_index in scored
            else f"**Visit {visit_index} · initialization** at {fmt_clock(before['time_of_day_minutes'])} (not scored)"
        )
        errors = [rows[o]["pred_xyz_error"] for o in shown if rows and rows[o]["pred_xyz_error"] is not None]
        mean_err = f" · mean top-1 error {sum(errors) / len(errors):.2f} {view.units}" if errors else ""
        st.markdown(
            f"**Day** {day_id} ({run.day_order.index(day_id) + 1}/{len(run.day_order)}) &nbsp;·&nbsp; "
            f"{visit_label} &nbsp;·&nbsp; "
            f"**Inspected:** {', '.join(r.replace('_', ' ') for r in rooms) or 'none'}  \n"
            f"<span style='color:{INK_SOFT}'>Showing {len(shown)} of {len(candidates)} objects{mean_err}"
            f"{' · filters active' if hidden_only or min_error > 0 else ''}</span>",
            unsafe_allow_html=True,
        )

    # ---- Maps -------------------------------------------------------------- #
    state = MapState(
        rows=rows, shown=shown, highlighted=highlighted, focus=focus, inspected_rooms=set(rooms),
        all_links=st.session_state["all_links"], fallback_observed=record["observation"]["observed_objects"],
        room_labels=room_labels,
    )
    show_list = st.session_state["miss_chip"] and bool(rows) and view.miss_threshold is not None
    if show_list:
        left, right, side = st.columns([1, 1, 0.72], gap="small")
    else:
        left, right = st.columns(2, gap="small")
    with left:
        st.plotly_chart(
            prediction_figure(run, view, state, x_range, y_range, phase),
            key="pred_map", config={"displaylogo": False},
        )
    with right:
        st.plotly_chart(actual_figure(run, view, state, x_range, y_range), key="actual_map", config={"displaylogo": False})
    if show_list:
        with side:
            miss_list(run, view, rows, misses, before, focus, f"{visit_index}::{phase}")
    st.caption(
        "● filled = observed this visit · ○ hollow = hidden · ◐ half-tone = mixed group · "
        "number = objects at the same spot, k/n = k of them highlighted (hover lists them) · "
        f"<span style='color:{ACCENT}'>■</span> highlighted · Predicted map: line from top-1 prediction "
        "to the hollow true position",
        unsafe_allow_html=True,
    )

    # ---- Filters and inspector (below the maps) ---------------------------- #
    c_filters, c_inspect = st.columns([1, 1.4], gap="large")
    with c_filters:
        st.markdown("**Filters** <span style='color:#6b7280'>(both maps)</span>", unsafe_allow_html=True)
        f1, f2, f3 = st.columns([1, 1.3, 1.3], vertical_alignment="bottom")
        with f1:
            st.toggle("Hidden only", key="hidden_only")
        with f2:
            st.number_input(
                f"Min top-1 error ({view.units})", min_value=0.0, step=0.5, key="min_error",
                help="0 disables the filter. When active, objects without a saved error (abstentions) are hidden.",
            )
        with f3:
            st.toggle("Links for all shown", key="all_links", help="Faint prediction → truth links for every object.")
    with c_inspect:
        st.markdown("**Inspect object**", unsafe_allow_html=True)
        options = [NONE_LABEL] + sorted(by_name, key=lambda n: (run.labels.get(by_name[n], "~"), object_sort_key(by_name[n])))
        st.selectbox("Object", options=options, key="focus_name", label_visibility="collapsed")
        if focus is not None and rows:
            row = rows[focus]
            truth = row["true_xyz"]
            table = [
                {
                    "rank": rank,
                    f"{view.axis_labels[0]}": round(project(c["xyz"], view)[0], 2),
                    f"{view.axis_labels[1]}": round(project(c["xyz"], view)[1], 2),
                    "confidence": c.get("confidence"),
                    f"xyz dist to truth ({view.units})": round(math.dist(c["xyz"], truth), 2),
                }
                for rank, c in enumerate(row["predicted_locations"], start=1)
            ]
            status = "observed" if row["observed_this_visit"] else "hidden"
            st.caption(
                f"{status} this visit · saved top-1 error {fmt_error(row['pred_xyz_error'], view.units)}"
                + ("" if table else " · abstained (no candidates)")
            )
            if table:
                st.dataframe(table, hide_index=True, width="stretch", height=min(38 + 35 * len(table), 220))


main()
