"""Whole-scene viewer for a saved benchmark run.

Launch:
    uv run --extra viz streamlit run viewer/app.py -- \
        --run-dir runs/a-test-42 \
        --view-config viewer/configs/homer_plus.json

The left map shows every object's top-ranked prediction; the right map shows
the actual scene (filled = observed this visit, hollow = hidden).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import plotly.colors as pc
import plotly.graph_objects as go
import streamlit as st

LAUNCH_EXAMPLE = (
    "uv run --extra viz streamlit run viewer/app.py -- \\\n"
    "    --run-dir runs/a-test-42 \\\n"
    "    --view-config viewer/configs/homer_plus.json"
)
MAP_HEIGHT = 680
PHASES = ("prior", "posterior")
PALETTE = pc.qualitative.Dark24 + pc.qualitative.Light24 + pc.qualitative.Alphabet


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
class ViewConfig:
    name: str
    indices: tuple[int, int]
    axis_labels: tuple[str, str]
    units: str
    show_grid: bool
    grid_step: float
    reverse_vertical_axis: bool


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
    if not (isinstance(grid_step, (int, float)) and grid_step > 0):
        problems.append("`grid_step` must be a positive number")
    if problems:
        fail(f"Invalid view config `{path}`:\n\n" + "\n".join(f"- {p}" for p in problems))

    return ViewConfig(
        name=raw.get("name", path.stem),
        indices=(indices[0], indices[1]),
        axis_labels=(labels[0], labels[1]),
        units=raw["units"],
        show_grid=raw["show_grid"],
        grid_step=float(grid_step),
        reverse_vertical_axis=raw["reverse_vertical_axis"],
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
    colors: dict[str, str]  # object_id -> stable color
    day_order: list[str]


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

    object_ids = set(labels) | {row["object_id"] for row in evaluation_rows}
    ordered = sorted(object_ids, key=object_sort_key)
    colors = {object_id: PALETTE[i % len(PALETTE)] for i, object_id in enumerate(ordered)}

    day_order: list[str] = []
    for index in sorted(visits):
        day_id = visits[index]["before"]["day_id"]
        if day_id not in day_order:
            day_order.append(day_id)

    return Run(visits=visits, rows=dict(rows), labels=labels, colors=colors, day_order=day_order)


def project(xyz, view: ViewConfig) -> tuple[float, float]:
    return float(xyz[view.indices[0]]), float(xyz[view.indices[1]])


def axis_bounds(visit_records: list[dict], evaluation_rows: list[dict], view: ViewConfig):
    """Fixed bounds covering every position in the run, shared by both maps."""
    points = []
    for row in evaluation_rows:
        points.append(project(row["true_xyz"], view))
        points.extend(project(c["xyz"], view) for c in row["predicted_locations"])
    for record in visit_records:
        points.extend(project(o["position_xyz"], view) for o in record["observation"]["observed_objects"])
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
            pad = max(0.05 * (hi - lo), 0.5)
            lo, hi = lo - pad, hi + pad
        bounds.append((lo, hi))

    # Equal aspect with identical bounds: grow the shorter axis to match the longer one.
    spans = [hi - lo for lo, hi in bounds]
    target = max(spans)
    bounds = [
        (lo - (target - span) / 2, hi + (target - span) / 2) if not view.show_grid else (lo, hi)
        for (lo, hi), span in zip(bounds, spans)
    ]
    return bounds[0], bounds[1]


# --------------------------------------------------------------------------- #
# Formatting
# --------------------------------------------------------------------------- #


def fmt_clock(minutes: float) -> str:
    minutes = int(round(minutes)) % (24 * 60)
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def fmt_conf(value) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def fmt_error(value, units: str) -> str:
    return "n/a" if value is None else f"{value:.2f} {units}"


def display_name(run: Run, object_id: str) -> str:
    return f"{run.labels.get(object_id, '?')} #{object_id}"


def colocated_note(points: dict[str, tuple[float, float]], run: Run) -> dict[str, str]:
    """For each object, list other displayed objects drawn at the same spot."""
    groups: dict[tuple[float, float], list[str]] = defaultdict(list)
    for object_id, (x, y) in points.items():
        groups[(round(x, 3), round(y, 3))].append(object_id)
    notes = {}
    for members in groups.values():
        for object_id in members:
            others = [display_name(run, o) for o in members if o != object_id]
            if not others:
                notes[object_id] = ""
            else:
                shown = ", ".join(others[:6]) + (f" +{len(others) - 6} more" if len(others) > 6 else "")
                notes[object_id] = f"<br><i>Same spot: {shown}</i>"
    return notes


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #


def base_figure(title: str, view: ViewConfig, x_range, y_range) -> go.Figure:
    fig = go.Figure()
    y_lo, y_hi = y_range
    axis_common = dict(zeroline=False, showline=True, linecolor="#999", mirror=True, constrain="domain")
    if view.show_grid:
        grid = dict(
            showgrid=False,
            dtick=view.grid_step,
            tick0=0,
            minor=dict(showgrid=True, tick0=view.grid_step / 2, dtick=view.grid_step, gridcolor="#d9d9d9"),
        )
    else:
        grid = dict(showgrid=True, gridcolor="#eeeeee")
    fig.update_layout(
        title=dict(text=title, x=0.01, font=dict(size=15)),
        height=MAP_HEIGHT,
        margin=dict(l=10, r=10, t=40, b=10),
        showlegend=False,
        hovermode="closest",
        plot_bgcolor="white",
        xaxis=dict(
            title=f"{view.axis_labels[0]} ({view.units})", range=list(x_range), **axis_common, **grid
        ),
        yaxis=dict(
            title=f"{view.axis_labels[1]} ({view.units})",
            range=[y_hi, y_lo] if view.reverse_vertical_axis else [y_lo, y_hi],
            scaleanchor="x",
            scaleratio=1,
            **axis_common,
            **grid,
        ),
        uirevision="map",  # keep zoom/pan while scrubbing
    )
    return fig


def add_links(fig: go.Figure, rows: dict[str, dict], shown: list[str], view: ViewConfig) -> None:
    xs, ys = [], []
    for object_id in shown:
        row = rows[object_id]
        if not row["predicted_locations"]:
            continue
        px_, py_ = project(row["predicted_locations"][0]["xyz"], view)
        tx, ty = project(row["true_xyz"], view)
        xs += [px_, tx, None]
        ys += [py_, ty, None]
    if xs:
        fig.add_trace(
            go.Scatter(
                x=xs, y=ys, mode="lines", hoverinfo="skip",
                line=dict(color="rgba(90,90,90,0.55)", width=1.2, dash="dot"),
            )
        )


def empty_message(fig: go.Figure, text: str) -> None:
    fig.add_annotation(
        text=text, xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
        font=dict(size=14, color="#777"),
    )


def prediction_figure(run, rows, shown, focus, view, x_range, y_range, show_links, phase) -> go.Figure:
    fig = base_figure(f"Top-1 prediction · {phase}", view, x_range, y_range)
    if not rows:
        empty_message(fig, "No predictions for this visit")
        return fig
    if show_links:
        add_links(fig, rows, shown, view)

    predicted = [o for o in shown if rows[o]["predicted_locations"]]
    if not predicted:
        empty_message(fig, "No objects match the filters" if not shown else "All shown objects abstained")
        return fig

    points = {o: project(rows[o]["predicted_locations"][0]["xyz"], view) for o in predicted}
    notes = colocated_note(points, run)
    hover = []
    for o in predicted:
        row = rows[o]
        top = row["predicted_locations"][0]
        hover.append(
            f"<b>{display_name(run, o)}</b><br>"
            f"Top-1 confidence: {fmt_conf(top.get('confidence'))}<br>"
            f"Top-1 error: {fmt_error(row['pred_xyz_error'], view.units)}<br>"
            f"Candidates: {len(row['predicted_locations'])}<br>"
            f"{'Observed' if row['observed_this_visit'] else 'Hidden'} this visit"
            f"{notes[o]}"
        )
    fig.add_trace(
        go.Scatter(
            x=[points[o][0] for o in predicted],
            y=[points[o][1] for o in predicted],
            mode="markers",
            marker=dict(
                size=[14 if o == focus else 11 for o in predicted],
                color=[run.colors[o] for o in predicted],
                opacity=[1.0 if focus in (None, o) else 0.35 for o in predicted],
                line=dict(color="white", width=1),
            ),
            hovertext=hover,
            hovertemplate="%{hovertext}<extra></extra>",
        )
    )

    if focus is not None and focus in rows:
        row = rows[focus]
        candidates = row["predicted_locations"]
        color = run.colors[focus]
        if candidates:
            cx, cy, hover = [], [], []
            for rank, cand in enumerate(candidates, start=1):
                x, y = project(cand["xyz"], view)
                cx.append(x)
                cy.append(y)
                hover.append(
                    f"<b>{display_name(run, focus)}</b><br>Rank {rank} of {len(candidates)}<br>"
                    f"Confidence: {fmt_conf(cand.get('confidence'))}"
                )
            fig.add_trace(
                go.Scatter(
                    x=cx, y=cy, mode="markers+text",
                    text=[str(r) for r in range(1, len(candidates) + 1)],
                    textposition="top center",
                    textfont=dict(size=12, color="black"),
                    marker=dict(
                        size=[max(20 - 2 * i, 10) for i in range(len(candidates))],
                        color="rgba(0,0,0,0)",
                        line=dict(color=color, width=2.5),
                        symbol="diamond-open",
                    ),
                    hovertext=hover,
                    hovertemplate="%{hovertext}<extra></extra>",
                )
            )
        tx, ty = project(row["true_xyz"], view)
        fig.add_trace(
            go.Scatter(
                x=[tx], y=[ty], mode="markers",
                marker=dict(size=16, symbol="star", color=color, line=dict(color="black", width=1)),
                hovertext=[f"<b>{display_name(run, focus)}</b><br>Actual position"],
                hovertemplate="%{hovertext}<extra></extra>",
            )
        )
    return fig


def actual_figure(run, rows, shown, focus, view, x_range, y_range, show_links, fallback_observed) -> go.Figure:
    fig = base_figure("Actual scene · ● observed  ○ hidden", view, x_range, y_range)

    if rows:
        points = {o: project(rows[o]["true_xyz"], view) for o in shown}
        observed = {o: rows[o]["observed_this_visit"] for o in shown}
        info = {
            o: (
                f"Top-1 confidence: {fmt_conf(rows[o]['predicted_locations'][0].get('confidence'))}<br>"
                if rows[o]["predicted_locations"] else "Abstained<br>"
            )
            + f"Top-1 error: {fmt_error(rows[o]['pred_xyz_error'], view.units)}<br>"
            for o in shown
        }
        if show_links:
            add_links(fig, rows, shown, view)
    else:
        # No evaluation rows (e.g. the first visit): only observed objects have known positions.
        points = {o["id"]: project(o["position_xyz"], view) for o in fallback_observed if o["id"] in shown}
        observed = {o: True for o in points}
        info = {o: "" for o in points}

    if not points:
        empty_message(fig, "No objects match the filters")
        return fig

    notes = colocated_note(points, run)
    for is_observed in (True, False):
        ids = [o for o in points if observed[o] == is_observed]
        if not ids:
            continue
        fig.add_trace(
            go.Scatter(
                x=[points[o][0] for o in ids],
                y=[points[o][1] for o in ids],
                mode="markers",
                marker=dict(
                    size=[14 if o == focus else 11 for o in ids],
                    symbol="circle" if is_observed else "circle-open",
                    color=[run.colors[o] for o in ids],
                    opacity=[1.0 if focus in (None, o) else 0.35 for o in ids],
                    line=dict(color="white", width=1) if is_observed else dict(width=2.5),
                ),
                hovertext=[
                    f"<b>{display_name(run, o)}</b><br>{info[o]}"
                    f"{'Observed' if is_observed else 'Hidden'} this visit{notes[o]}"
                    for o in ids
                ],
                hovertemplate="%{hovertext}<extra></extra>",
            )
        )

    if focus is not None and focus in points:
        fx, fy = points[focus]
        fig.add_trace(
            go.Scatter(
                x=[fx], y=[fy], mode="markers", hoverinfo="skip",
                marker=dict(size=24, symbol="circle-open", color="black", line=dict(width=1.5)),
            )
        )
    return fig


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #


def main() -> None:
    st.set_page_config(page_title="Scene viewer", layout="wide")
    st.markdown(
        "<style>.block-container{padding-top:1.2rem;padding-bottom:0.5rem}</style>",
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

    # ---- Controls ---------------------------------------------------------- #
    c_visit, c_phase = st.columns([6, 1.4], vertical_alignment="bottom")
    with c_visit:
        visit_index = st.select_slider("Visit", options=visit_indices, value=visit_indices[0])
    with c_phase:
        phase = st.segmented_control(
            "Phase", options=PHASES, default="prior", required=True,
            format_func=str.capitalize, key="phase",
        )

    record = run.visits[visit_index]
    rows = run.rows.get((visit_index, phase), {})

    c_hidden, c_err, c_links, c_focus = st.columns([1, 1.4, 1, 2.4], vertical_alignment="bottom")
    with c_hidden:
        hidden_only = st.toggle("Hidden only", key="hidden_only")
    with c_err:
        min_error = st.number_input(
            f"Min top-1 error ({view.units})", min_value=0.0, value=0.0, step=0.5, key="min_error",
            help="0 disables the filter. When active, objects without a saved error (abstentions) are hidden.",
        )
    with c_links:
        show_links = st.toggle("Prediction → actual links", key="links")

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

        total = len(candidates)
    else:
        observed_ids = [o["id"] for o in record["observation"]["observed_objects"]]
        candidates = sorted(set(observed_ids), key=object_sort_key)

        def keep(object_id: str) -> bool:
            # Without rows every known object is observed and has no error.
            return not hidden_only and min_error <= 0

        total = len(candidates)
    shown = [o for o in candidates if keep(o)]

    with c_focus:
        by_name = {display_name(run, o): o for o in shown}
        options = ["— none —"] + sorted(by_name, key=lambda n: (run.labels.get(by_name[n], "~"), object_sort_key(by_name[n])))
        previous = st.session_state.get("focus_id")
        previous_name = display_name(run, previous) if previous is not None else None
        choice = st.selectbox(
            "Inspect object (ranked candidates)",
            options=options,
            index=options.index(previous_name) if previous_name in by_name else 0,
        )
        focus = by_name.get(choice)
        st.session_state["focus_id"] = focus

    # ---- Visit summary ----------------------------------------------------- #
    before = record["before"]
    day_id = before["day_id"]
    day_number = run.day_order.index(day_id) + 1
    rooms = record["observation"]["inspected_room_ids"]
    errors = [rows[o]["pred_xyz_error"] for o in shown if rows and rows[o]["pred_xyz_error"] is not None]
    mean_err = f" · mean top-1 error {sum(errors) / len(errors):.2f} {view.units}" if errors else ""
    st.markdown(
        f"**Day** {day_id} ({day_number}/{len(run.day_order)}) &nbsp;·&nbsp; "
        f"**Visit** {visit_index} at {fmt_clock(before['time_of_day_minutes'])} &nbsp;·&nbsp; "
        f"**Inspected rooms:** {', '.join(r.replace('_', ' ') for r in rooms) or 'none'}  \n"
        f"<span style='color:#666'>Showing {len(shown)} of {total} objects{mean_err} · "
        f"{view.name}</span>",
        unsafe_allow_html=True,
    )
    if not rows:
        st.info(
            f"Visit {visit_index} has no {phase} predictions. "
            "The actual-scene map shows only the objects observed at this visit."
        )

    # ---- Maps -------------------------------------------------------------- #
    left, right = st.columns(2, gap="small")
    with left:
        st.plotly_chart(
            prediction_figure(run, rows, shown, focus, view, x_range, y_range, show_links, phase),
            key="pred_map", config={"displaylogo": False},
        )
    with right:
        st.plotly_chart(
            actual_figure(
                run, rows, shown, focus, view, x_range, y_range, show_links,
                record["observation"]["observed_objects"],
            ),
            key="actual_map", config={"displaylogo": False},
        )


main()
