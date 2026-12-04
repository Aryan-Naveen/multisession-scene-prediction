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


def base_figure(title: str, view: ViewConfig, x_range, y_range, inspected_rooms: set[str]) -> go.Figure:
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
    add_house(fig, view, inspected_rooms)
    return fig


def add_house(fig: go.Figure, view: ViewConfig, inspected_rooms: set[str]) -> None:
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
        xs = [p[0] for p in room.polygon]
        ys = [p[1] for p in room.polygon]
        top = min(ys) if view.reverse_vertical_axis else max(ys)
        fig.add_annotation(
            x=min(xs), y=top, xref="x", yref="y", xanchor="left", yanchor="top", xshift=4, yshift=-3,
            text=room.label + (" · <b>inspected</b>" if inspected else ""), showarrow=False,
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


def add_links(fig: go.Figure, state: MapState, view: ViewConfig) -> None:
    """Prediction → truth links: accent for highlighted objects, faint grey for the rest if asked."""
    buckets = {True: ([], []), False: ([], [])}
    for object_id in state.shown:
        row = state.rows[object_id]
        hot = object_id in state.highlighted
        if not row["predicted_locations"] or not (hot or state.all_links):
            continue
        px, py = project(row["predicted_locations"][0]["xyz"], view)
        tx, ty = project(row["true_xyz"], view)
        xs, ys = buckets[hot]
        xs += [px, tx, None]
        ys += [py, ty, None]
    styles = {False: dict(color="rgba(91,102,117,0.35)", width=1, dash="dot"), True: dict(color=ACCENT, width=1.6)}
    for hot in (False, True):
        xs, ys = buckets[hot]
        if xs:
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", hoverinfo="skip", line=styles[hot]))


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
    (observed=None) are always filled.
    """
    groups: dict[tuple[float, float], list[str]] = defaultdict(list)
    for object_id, (x, y) in points.items():
        groups[(round(x, 3), round(y, 3))].append(object_id)

    glyphs = []
    for members in groups.values():
        x, y = points[members[0]]
        hot = any(o in state.highlighted for o in members)
        color = ACCENT if hot else (MUTED if state.highlighted else SLATE)
        if observed is None:
            fill_state = "filled"
        else:
            seen = [observed[o] for o in members]
            fill_state = "filled" if all(seen) else ("hollow" if not any(seen) else "mixed")
        members = sorted(members, key=lambda o: (o not in state.highlighted, run.labels.get(o, "~")))
        header = f"<b>{len(members)} objects here</b><br>" if len(members) > 1 else ""
        hover = header + "<br>".join(
            member_line(run, view, state, o, None if observed is None else observed[o]) for o in members[:14]
        )
        if len(members) > 14:
            hover += f"<br>… {len(members) - 14} more"
        glyphs.append((hot, x, y, len(members), color, fill_state, hover))

    glyphs.sort(key=lambda g: (g[0], g[3]))  # highlighted drawn last (on top)
    fills = {"filled": lambda c: c, "hollow": lambda c: "white", "mixed": lambda c: tint(c, 0.35)}
    fig.add_trace(go.Scatter(
        x=[g[1] for g in glyphs],
        y=[g[2] for g in glyphs],
        mode="markers+text",
        text=[str(g[3]) if g[3] > 1 else "" for g in glyphs],
        textposition="middle center",
        textfont=dict(size=10, color=["white" if g[5] == "filled" else INK for g in glyphs]),
        marker=dict(
            symbol="circle",
            size=[(19 if g[3] > 1 else 11) + (2 if g[0] else 0) for g in glyphs],
            color=[fills[g[5]](g[4]) for g in glyphs],
            line=dict(
                color=["white" if g[5] == "filled" else g[4] for g in glyphs],
                width=[1 if g[5] == "filled" else 2 for g in glyphs],
            ),
            opacity=[1.0 if g[0] or not state.highlighted else 0.75 for g in glyphs],
        ),
        hovertext=[g[6] for g in glyphs],
        hovertemplate="%{hovertext}<extra></extra>",
    ))


def prediction_figure(run, view, state: MapState, x_range, y_range, phase: str) -> go.Figure:
    fig = base_figure(f"Predicted · top-1 · {phase}", view, x_range, y_range, state.inspected_rooms)
    if not state.rows:
        empty_message(fig, "Initialization visit: no predictions are scored")
        return fig
    predicted = [o for o in state.shown if state.rows[o]["predicted_locations"]]
    if not predicted:
        empty_message(fig, "No objects match the filters" if not state.shown else "All shown objects abstained")
        return fig
    add_links(fig, state, view)
    points = {o: project(state.rows[o]["predicted_locations"][0]["xyz"], view) for o in predicted}
    add_glyphs(fig, run, view, state, points, observed=None)

    focus = state.focus
    if focus is not None and focus in state.rows:
        row = state.rows[focus]
        candidates = row["predicted_locations"]
        if candidates:
            fig.add_trace(go.Scatter(
                x=[project(c["xyz"], view)[0] for c in candidates],
                y=[project(c["xyz"], view)[1] for c in candidates],
                mode="markers+text",
                text=[str(r) for r in range(1, len(candidates) + 1)],
                textposition="top right",
                textfont=dict(size=12, color=ACCENT),
                marker=dict(
                    size=[max(24 - 3 * i, 12) for i in range(len(candidates))],
                    symbol="diamond-open", color=ACCENT, line=dict(width=2),
                ),
                hovertext=[
                    f"<b>{display_name(run, focus)}</b><br>Rank {r} of {len(candidates)} · "
                    f"conf {fmt_conf(c.get('confidence'))}"
                    for r, c in enumerate(candidates, start=1)
                ],
                hovertemplate="%{hovertext}<extra></extra>",
            ))
        tx, ty = project(row["true_xyz"], view)
        fig.add_trace(go.Scatter(
            x=[tx], y=[ty], mode="markers",
            marker=dict(size=17, symbol="star", color=ACCENT, line=dict(color="white", width=1)),
            hovertext=[f"<b>{display_name(run, focus)}</b><br>Actual position"],
            hovertemplate="%{hovertext}<extra></extra>",
        ))
    return fig


def actual_figure(run, view, state: MapState, x_range, y_range) -> go.Figure:
    fig = base_figure("Actual scene", view, x_range, y_range, state.inspected_rooms)
    if state.rows:
        points = {o: project(state.rows[o]["true_xyz"], view) for o in state.shown}
        observed = {o: state.rows[o]["observed_this_visit"] for o in state.shown}
        add_links(fig, state, view)
    else:
        # Initialization visit: only the observed objects have known positions.
        points = {o["id"]: project(o["position_xyz"], view) for o in state.fallback_observed if o["id"] in state.shown}
        observed = {o: True for o in points}
    if not points:
        empty_message(fig, "No objects match the filters")
        return fig
    add_glyphs(fig, run, view, state, points, observed)
    if state.focus is not None and state.focus in points:
        fx, fy = points[state.focus]
        fig.add_trace(go.Scatter(
            x=[fx], y=[fy], mode="markers", hoverinfo="skip",
            marker=dict(size=26, symbol="circle-open", color=ACCENT, line=dict(width=2)),
        ))
    return fig


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #


def toggle_chip() -> None:
    st.session_state["miss_chip"] = not st.session_state["miss_chip"]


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
    visit_indices = sorted(run.visits)
    scored = set(run.scored_visits)

    # Widgets below the maps are read here first, so their state needs defaults up front.
    st.session_state.setdefault("visit", visit_indices[0])
    st.session_state.setdefault("hidden_only", False)
    st.session_state.setdefault("min_error", 0.0)
    st.session_state.setdefault("all_links", False)
    st.session_state.setdefault("miss_chip", False)
    st.session_state.setdefault("focus_name", NONE_LABEL)

    # ---- Visit controls (above the maps) ----------------------------------- #
    c_visit, c_jump, c_phase = st.columns([7, 1.5, 1.6], vertical_alignment="bottom")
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
    with c_phase:
        phase = st.segmented_control(
            "Phase", options=PHASES, default="prior", required=True,
            format_func=str.capitalize, key="phase",
        )

    record = run.visits[visit_index]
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
    c_chip, c_info = st.columns([1.6, 7], vertical_alignment="center")
    with c_chip:
        if view.miss_threshold is not None:
            active = st.session_state["miss_chip"]
            st.button(
                f"{'✓ ' if active else ''}Hidden misses ≥ {view.miss_threshold:g} {view.units} · {len(misses)}",
                key="miss_chip_button", type="primary" if active else "secondary", width="stretch",
                on_click=toggle_chip, disabled=not rows,
                help="Highlight objects hidden this visit whose saved top-1 error is at least the "
                "threshold, and draw their prediction → truth links.",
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
    )
    left, right = st.columns(2, gap="small")
    with left:
        st.plotly_chart(
            prediction_figure(run, view, state, x_range, y_range, phase),
            key="pred_map", config={"displaylogo": False},
        )
    with right:
        st.plotly_chart(actual_figure(run, view, state, x_range, y_range), key="actual_map", config={"displaylogo": False})
    st.caption(
        "● filled = observed this visit · ○ hollow = hidden · ◐ half-tone = mixed group · "
        "number = objects at the same spot (hover lists them) · "
        f"<span style='color:{ACCENT}'>■</span> highlighted, with prediction → truth links",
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
