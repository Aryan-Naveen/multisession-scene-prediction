"""Dependency-free SVG/HTML pictures of a gridworld spec and its generated days.

``mood_table_svg`` draws P(cell | mood, object) as one heatmap per mood and
object. ``scene_svg`` draws one snapshot: rooms, doors, furniture and
objects, plus a visit's trajectory with the cells it did not see fogged.
``prediction_layer`` overlays a model's guesses on a scene. ``render_gridworld_html`` builds an
interactive two-tab player over a run of replay days and models.

Icons and colors are looked up by object id, then label, so a new spec still
renders; add entries to OBJECT_STYLE and ROOM_COLORS to dress it up.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from html import escape

from ..datasets.gridworld import GridworldSpec, cell_of
from ..datasets.timeline import Snapshot
from ..evaluation.metrics import pool_observation_gain, pool_visits, summarize_visits
from ..evaluation.records import EvaluationRow, ReplayDay, VisitRecord, to_json
from ..protocol.sessions import Session

PAPER = "#fbf8f1"
CARD = "#ffffff"
INK = "#2f3a3a"
MUTED = "#8b8f86"
LINE = "#ebe5d8"
WALL = "#b9ad97"
HEAT_LOW = (247, 246, 238)
HEAT_HIGH = (14, 94, 87)
ROBOT = "#3f8f86"

ROOM_COLORS = {
    "bedroom": "#f4e7f1",
    "living_room": "#fdf0dc",
    "kitchen": "#e6f2e4",
    "entryway": "#e4eef6",
}
FALLBACK_ROOM_COLORS = ("#f4e7f1", "#fdf0dc", "#e6f2e4", "#e4eef6", "#f6ecd9", "#ece8f6")

# id or label -> (icon, color)
OBJECT_STYLE = {
    "keys": ("🔑", "#f2c14e"),
    "bowl": ("🥣", "#e8836b"),
    "mug": ("☕", "#6bb4d6"),
    "book": ("📗", "#7fbf8e"),
    "backpack": ("🎒", "#a48bd1"),
    "bed": ("🛏️", "#dcc8e6"),
    "couch": ("🛋️", "#f3c597"),
    "dinner_table": ("🍽️", "#dcbf98"),
}
FALLBACK_OBJECT_COLORS = ("#f2c14e", "#e8836b", "#6bb4d6", "#7fbf8e", "#a48bd1", "#e59cc0")
MOOD_COLORS = ("#5b7f3a", "#8e5a78", "#4d6f8a", "#c0793a", "#6a6a9e", "#3f8f86")

FONT = "'Nunito', ui-rounded, 'SF Pro Rounded', system-ui, sans-serif"


def _object_style(spec: GridworldSpec, object_id: str, label: str) -> tuple[str, str]:
    if object_id in OBJECT_STYLE:
        return OBJECT_STYLE[object_id]
    if label in OBJECT_STYLE:
        return OBJECT_STYLE[label]
    ids = [o.id for o in (*spec.fixed_objects, *spec.objects)]
    return ("●", FALLBACK_OBJECT_COLORS[ids.index(object_id) % len(FALLBACK_OBJECT_COLORS)])


def _room_color(spec: GridworldSpec, room_id: str) -> str:
    if room_id in ROOM_COLORS:
        return ROOM_COLORS[room_id]
    return FALLBACK_ROOM_COLORS[spec.room_ids.index(room_id) % len(FALLBACK_ROOM_COLORS)]


def mood_color(spec: GridworldSpec, mood_id: str) -> str:
    return MOOD_COLORS[[m.id for m in spec.moods].index(mood_id) % len(MOOD_COLORS)]


def _heat(value: float) -> str:
    t = value**0.85
    r, g, b = (round(lo + (hi - lo) * t) for lo, hi in zip(HEAT_LOW, HEAT_HIGH))
    return f"#{r:02x}{g:02x}{b:02x}"


def _text(x, y, content, *, size=12, weight=400, fill=INK, anchor="start", extra="") -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}" font-family="{FONT}" {extra}>{escape(str(content))}</text>')


def _icon(x, y, icon, size) -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size:.1f}" text-anchor="middle" '
            f'dominant-baseline="central">{icon}</text>')


def _house_outline(spec: GridworldSpec, cell: float, *, walls: float, opacity: float = 1.0) -> list[str]:
    """Interior walls, with gaps at doors, and the outer border, in grid-local pixels."""
    grid = spec.grid
    segments = []
    for col, row in grid.cells():
        if col + 1 < grid.width and spec.is_wall((col, row), (col + 1, row)):
            segments.append(f"M{(col + 1) * cell} {row * cell}v{cell}")
        if row + 1 < grid.height and spec.is_wall((col, row), (col, row + 1)):
            segments.append(f"M{col * cell} {(row + 1) * cell}h{cell}")
    w, h = grid.width * cell, grid.height * cell
    return [
        f'<path d="{"".join(segments)}" fill="none" stroke="{WALL}" stroke-width="{walls}" '
        f'stroke-linecap="round" opacity="{opacity}"/>',
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="{cell * 0.4:.1f}" fill="none" '
        f'stroke="{WALL}" stroke-width="{walls * 1.5}" opacity="{opacity}"/>',
    ]


def _cells_path(cells, cell: float) -> str:
    return "".join(f"M{c * cell} {r * cell}h{cell}v{cell}h{-cell}z" for c, r in cells)


def mood_table_svg(spec: GridworldSpec, *, cell: float = 6) -> str:
    """One heatmap of P(cell | mood, object) per mood (rows) and movable object (columns)."""
    grid = spec.grid
    panel_w, panel_h = grid.width * cell, grid.height * cell
    label_w, col_w, header_h, row_h = 104, max(panel_w + 24, 104), 50, panel_h + 24
    width = label_w + col_w * len(spec.objects) + 8
    height = header_h + row_h * len(spec.moods) + 4
    total_weight = sum(m.weight for m in spec.moods)

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">']
    parts.append(_text(12, header_h / 2 + 5, "hidden mood", size=12, fill=MUTED))
    for j, obj in enumerate(spec.objects):
        icon, color = _object_style(spec, obj.id, obj.label)
        cx = label_w + j * col_w + 12 + 11
        cy = header_h / 2
        parts.append(f'<circle cx="{cx}" cy="{cy}" r="12" fill="{color}33" stroke="{color}" stroke-width="1.5"/>')
        parts.append(_icon(cx, cy + 1, icon, 13))
        parts.append(_text(cx + 18, cy + 5, obj.label.capitalize(), size=14, weight=700))

    for i, mood in enumerate(spec.moods):
        top = header_h + i * row_h
        parts.append(f'<rect class="mood-row" data-mood="{escape(mood.id)}" x="2" y="{top + 2}" width="{width - 4}" '
                     f'height="{row_h - 4}" rx="10" fill="{mood_color(spec, mood.id)}" opacity="0"/>')
        parts.append(f'<line x1="0" y1="{top}" x2="{width}" y2="{top}" stroke="{LINE}" stroke-width="1"/>')
        mid = top + row_h / 2
        parts.append(f'<rect x="12" y="{mid - 15}" width="5" height="30" rx="2" fill="{mood_color(spec, mood.id)}"/>')
        parts.append(_text(26, mid + 1, f"Mood {mood.id}", size=17, weight=800))
        parts.append(_text(26, mid + 17, f"p = {mood.weight / total_weight:.2f}", size=11, fill=MUTED))

        for j, obj in enumerate(spec.objects):
            ox, oy = label_w + j * col_w + 12, top + 12
            probabilities = spec.cell_probabilities(mood.id, obj.id)
            peak = max(probabilities)
            parts.append(f'<g transform="translate({ox},{oy})">')
            parts.append(f'<clipPath id="clip-{i}-{j}"><rect width="{panel_w}" height="{panel_h}" rx="3"/></clipPath>')
            parts.append(f'<g clip-path="url(#clip-{i}-{j})">')
            for (col, row), p in zip(grid.cells(), probabilities):
                parts.append(f'<rect x="{col * cell}" y="{row * cell}" width="{cell + 0.3}" height="{cell + 0.3}" '
                             f'fill="{_heat(p / peak)}"/>')
            for k in range(1, grid.width):
                parts.append(f'<line x1="{k * cell}" y1="0" x2="{k * cell}" y2="{panel_h}" stroke="#ffffff" '
                             f'stroke-width="0.4" opacity="0.35"/>')
            for k in range(1, grid.height):
                parts.append(f'<line x1="0" y1="{k * cell}" x2="{panel_w}" y2="{k * cell}" stroke="#ffffff" '
                             f'stroke-width="0.4" opacity="0.35"/>')
            for f in spec.fixed_objects:
                parts.append(f'<rect x="{f.rect.x * cell}" y="{f.rect.y * cell}" width="{f.rect.width * cell}" '
                             f'height="{f.rect.height * cell}" rx="1.5" fill="none" stroke="{WALL}" '
                             f'stroke-width="0.8" stroke-dasharray="2 1.5" opacity="0.8"/>')
            parts.append("</g>")
            parts += _house_outline(spec, cell, walls=0.8, opacity=0.6)
            parts.append("</g>")
    parts.append("</svg>")
    return "".join(parts)


def scene_svg(
    spec: GridworldSpec,
    snapshot: Snapshot,
    *,
    caption: str = "",
    mood: str | None = None,
    session: Session | None = None,
    previous: Snapshot | None = None,
    cell: float = 22,
    uid: str = "0",
    overlays: Sequence[str] = (),
) -> str:
    """One snapshot, optionally with the visit that observed it.

    A trajectory session draws its path, ending at the robot, and fogs the
    cells it did not see; a room-level session fogs the rooms it skipped.
    With ``previous``, a dashed arrow runs from each moved object's earlier cell.
    Give each SVG on one page its own ``uid``: browsers do not draw patterns or
    markers whose definition sits in a hidden SVG. The mood chip and move
    arrows carry class ``ep``; ``overlays`` (SVG in grid pixels) go on top.
    """
    grid = spec.grid
    pad, header = 10, 32
    w, h = grid.width * cell, grid.height * cell
    width, height = w + 2 * pad, header + h + pad

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">']
    parts.append(f'<defs><pattern id="gw-fog-{uid}" width="6" height="6" patternUnits="userSpaceOnUse" '
                 'patternTransform="rotate(45)"><rect width="6" height="6" fill="#f3efe6"/>'
                 '<line x1="0" y1="0" x2="0" y2="6" stroke="#e2dccf" stroke-width="2"/></pattern>'
                 f'<marker id="gw-arrow-{uid}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" '
                 f'orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{MUTED}"/></marker></defs>')
    parts.append(_text(pad + 2, 21, caption, size=13, weight=800))
    if mood is not None:
        chip_w = 66
        color = mood_color(spec, mood)
        parts.append(f'<g class="ep"><rect x="{width - pad - chip_w}" y="7" width="{chip_w}" height="20" rx="10" '
                     f'fill="{color}"/>')
        parts.append(_text(width - pad - chip_w / 2, 21, f"Mood {mood}", size=11, weight=800, fill="#fff",
                           anchor="middle") + "</g>")

    parts.append(f'<g transform="translate({pad},{header})">')
    for room in spec.rooms:
        r = room.rect
        parts.append(f'<rect x="{r.x * cell}" y="{r.y * cell}" width="{r.width * cell}" height="{r.height * cell}" '
                     f'fill="{_room_color(spec, room.id)}"/>')
    for k in range(1, grid.width):
        parts.append(f'<line x1="{k * cell}" y1="0" x2="{k * cell}" y2="{h}" stroke="{WALL}" stroke-width="0.5" '
                     f'opacity="0.22"/>')
    for k in range(1, grid.height):
        parts.append(f'<line x1="0" y1="{k * cell}" x2="{w}" y2="{k * cell}" stroke="{WALL}" stroke-width="0.5" '
                     f'opacity="0.22"/>')

    for f in spec.fixed_objects:
        icon, color = _object_style(spec, f.id, f.label)
        r = f.rect
        parts.append(f'<rect x="{r.x * cell + 2}" y="{r.y * cell + 2}" width="{r.width * cell - 4}" '
                     f'height="{r.height * cell - 4}" rx="{cell * 0.3:.1f}" fill="{color}" stroke="#00000022" '
                     f'stroke-width="1"/>')
        cx, cy = r.center
        parts.append(_icon(cx * cell, cy * cell, icon, min(r.width, r.height) * cell * 0.5))

    path = session.trajectory if session is not None else ()
    if path:
        points = " ".join(f"{(c + 0.5) * cell:.1f},{(r + 0.5) * cell:.1f}" for c, r in path)
        parts.append(f'<polyline class="robot-path" pathLength="1" points="{points}" fill="none" stroke="{ROBOT}" '
                     f'stroke-width="{cell * 0.14:.1f}" stroke-opacity="0.45" stroke-linejoin="round" '
                     f'stroke-linecap="round"/>')
        sx, sy = ((v + 0.5) * cell for v in path[0])
        parts.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="{cell * 0.2:.1f}" fill="#fff" stroke="{ROBOT}" '
                     f'stroke-width="2"/>')

    movable = {o.id for o in spec.objects}
    if previous is not None:
        before = {o.id: cell_of(spec, o) for o in previous.objects if o.id in movable}
        arrows = []
        for obj in snapshot.objects:
            start, end = before.get(obj.id), cell_of(spec, obj)
            if obj.id in movable and start is not None and start != end:
                _, color = _object_style(spec, obj.id, obj.label)
                (x1, y1), (x2, y2) = (((c + 0.5) * cell, (r + 0.5) * cell) for c, r in (start, end))
                shrink = cell * 0.5 / max(math.dist((x1, y1), (x2, y2)), 1e-9)
                x2, y2 = x2 - (x2 - x1) * shrink, y2 - (y2 - y1) * shrink
                arrows.append(f'<circle cx="{x1:.1f}" cy="{y1:.1f}" r="{cell * 0.16:.1f}" fill="{color}" opacity="0.6"/>'
                              f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" '
                              f'stroke-width="1.6" stroke-dasharray="4 3" marker-end="url(#gw-arrow-{uid})"/>')
        parts.append(f'<g class="moves ep">{"".join(arrows)}</g>')
    by_cell = defaultdict(list)
    for obj in snapshot.objects:
        if obj.id in movable:
            by_cell[cell_of(spec, obj)].append(obj)
    radius = cell * 0.42
    for (col, row), objs in by_cell.items():
        spread = 0 if len(objs) == 1 else cell * 0.22
        for k, obj in enumerate(objs):
            angle = 2 * math.pi * k / len(objs) - math.pi / 2
            x = (col + 0.5) * cell + spread * math.cos(angle)
            y = (row + 0.5) * cell + spread * math.sin(angle)
            icon, color = _object_style(spec, obj.id, obj.label)
            parts.append(f'<g><title>{escape(obj.label)}</title>'
                         f'<circle cx="{x:.1f}" cy="{y + 1:.1f}" r="{radius:.1f}" fill="#00000014"/>'
                         f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius:.1f}" fill="#fff" stroke="{color}" '
                         f'stroke-width="2"/>{_icon(x, y + 0.5, icon, cell * 0.5)}</g>')

    if session is not None:
        if session.visible_cells:
            seen = set(session.visible_cells)
            unseen = [c for c in grid.cells() if c not in seen]
        else:
            unseen = [c for c in grid.cells() if spec.room_at(c) not in session.inspected_room_ids]
        if unseen:
            parts.append(f'<path class="fog" d="{_cells_path(unseen, cell)}" fill="url(#gw-fog-{uid})" opacity="0.82"/>')

    parts += _house_outline(spec, cell, walls=2)
    if path:
        ex, ey = ((v + 0.5) * cell for v in path[-1])
        parts.append(f'<g class="robot"><title>robot ({len(path)} cells walked)</title>'
                     f'<circle cx="{ex:.1f}" cy="{ey + 1:.1f}" r="{cell * 0.48:.1f}" fill="#00000018"/>'
                     f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="{cell * 0.48:.1f}" fill="{ROBOT}"/>'
                     f'{_icon(ex, ey + 0.5, "🤖", cell * 0.58)}</g>')
    parts += overlays

    for room in spec.rooms:
        r = room.rect
        parts.append(_text(r.x * cell + 5, r.y * cell + 12, room.id.replace("_", " "), size=9, weight=700, fill=MUTED,
                           extra='letter-spacing="0.6"'))
    parts.append("</g></svg>")
    return "".join(parts)




# ---- Predictions and the interactive page ----

HIT = "#2e8540"
MISS = "#c8423b"
MODEL_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600")  # Categorical slots 1-4, in fixed order.
# The oracle is drawn in ink, not a series hue, dashed and directly labelled.
REFERENCE_STYLE = {"knows-mood": ("#2f3a3a", "7 4")}
PHASES = ("posterior", "prior")


def _clock(minutes: float) -> str:
    hours, mins = divmod(round(minutes), 60)
    return f"{hours:02d}:{mins:02d}"


def _px(spec: GridworldSpec, xyz, cell: float) -> tuple[float, float]:
    """Grid-local pixels of a world position."""
    return xyz[0] / spec.grid.cell_m * cell, xyz[2] / spec.grid.cell_m * cell


def prediction_layer(
    spec: GridworldSpec,
    rows: Sequence[EvaluationRow],
    *,
    phase: str,
    hit_radius_m: float,
    cell: float,
    key: str,
) -> str:
    """A model's guesses for one visit, as an overlay for ``scene_svg``.

    Each scored movable object gets a dashed ghost token at its top candidate,
    badged ✓ when within ``hit_radius_m`` of the truth and ✗ (with a dashed line
    to the true position) otherwise. Its 2nd and 3rd candidates are dots whose
    opacity follows their confidence; an object with no candidates gets "?".
    The posterior skips objects seen this visit, as the metrics do.
    """
    labels = {o.id: o.label for o in spec.objects}
    radius = cell * 0.42
    lines, marks = [], []
    for row in rows:
        if row.object_id not in labels or (phase == "posterior" and row.observed_this_visit):
            continue
        label = labels[row.object_id]
        icon, color = _object_style(spec, row.object_id, label)
        tx, ty = _px(spec, row.true_xyz, cell)
        if not row.predicted_locations:
            marks.append(f'<g><title>{escape(label)}: no prediction</title>'
                         f'<circle cx="{tx + radius:.1f}" cy="{ty - radius:.1f}" r="{cell * 0.22:.1f}" fill="{INK}"/>'
                         + _text(tx + radius, ty - radius + 3.5, "?", size=10, weight=800, fill="#fff", anchor="middle")
                         + "</g>")
            continue
        top, *rest = row.predicted_locations[:3]
        for cand in rest:
            cx, cy = _px(spec, cand.xyz, cell)
            marks.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{cell * 0.17:.1f}" fill="{color}" stroke="#fff" '
                         f'stroke-width="2" opacity="{0.25 + 0.75 * cand.confidence:.2f}">'
                         f'<title>{escape(label)}: candidate, confidence {cand.confidence:.2f}</title></circle>')
        px, py = _px(spec, top.xyz, cell)
        error = math.dist(top.xyz, row.true_xyz)
        hit = error <= hit_radius_m
        if not hit:
            lines.append(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{tx:.1f}" y2="{ty:.1f}" stroke="{MISS}" '
                         f'stroke-width="1.5" stroke-dasharray="3 3" opacity="0.8"/>'
                         f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="{radius + 2:.1f}" fill="none" stroke="{MISS}" '
                         f'stroke-width="1.5" opacity="0.8"/>')
        verdict = "within the hit radius" if hit else f"{error:.2f} m from the true position"
        bx, by = px + radius * 0.8, py - radius * 0.8
        marks.append(
            f'<g><title>{escape(label)}: predicted here, confidence {top.confidence:.2f}, {verdict}</title>'
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{radius:.1f}" fill="#fff" fill-opacity="0.92" stroke="{color}" '
            f'stroke-width="2" stroke-dasharray="3 2"/>'
            f'<g opacity="0.65">{_icon(px, py + 0.5, icon, cell * 0.46)}</g>'
            f'<circle cx="{bx:.1f}" cy="{by:.1f}" r="{cell * 0.2:.1f}" fill="{HIT if hit else MISS}" stroke="#fff" '
            f'stroke-width="1.5"/>'
            + _text(bx, by + 3.2, "✓" if hit else "✗", size=9, weight=800, fill="#fff", anchor="middle")
            + "</g>"
        )
    return f'<g class="pred" data-key="{escape(key)}">{"".join(lines + marks)}</g>'


def _phase_metrics(summary, rows: Sequence[EvaluationRow], phase: str) -> dict:
    """One visit's metrics, keyed as ``pool_visits``, plus the raw counts the chart pools over windows."""
    out = pool_visits([summary], rows, phase)
    loc = getattr(summary, phase).all_objects
    out["hits"] = {str(k): v for k, v in loc.num_hits.items()}
    out["errors"] = [round(r.pred_xyz_error, 4) for r in rows if r.phase == phase and r.pred_xyz_error is not None
                     and not (phase == "posterior" and r.observed_this_visit)]
    return out


def render_gridworld_html(
    spec: GridworldSpec,
    days: Sequence[ReplayDay],
    results: Mapping[str, tuple[Sequence[VisitRecord], Sequence[EvaluationRow]]] | None = None,
    *,
    references: Mapping[str, tuple[Sequence[VisitRecord], Sequence[EvaluationRow]]] | None = None,
    hit_radius_m: float = 1.0,
    move_threshold_m: float = 0.1,
) -> str:
    """An interactive player over every visit of every day, with two tabs.

    *Predictions* overlays each model's guesses (``prediction_layer``) and shows
    movement precision/recall/F1 and Hit@K per visit and pooled, with a chart
    of cumulative (or per-visit) metrics over the replay. *Episode* shows the hidden mood, coverage, the mood table
    and where objects moved since the previous visit.

    ``results`` maps a model name to the ``Simulation.run()`` output on these
    days; ``references`` does the same for oracles (models.oracles), which are
    drawn as a dashed ceiling. Metrics are recomputed here on movable objects only, since furniture
    never moves. ``hit_radius_m`` and ``move_threshold_m`` default to the
    benchmark's; a hit radius below half a cell scores the exact cell.
    Keys: left/right step, space plays. The URL hash ``#N/model/phase/tab``
    (e.g. ``#5/histogram/prior/episode``; trailing parts optional) opens and
    tracks a view.
    """
    from ..models.oracles import REFERENCE_LABELS, expected_hit_rates

    results = dict(results or {})
    references = dict(references or {})
    if len(results) > len(MODEL_COLORS):
        raise ValueError(f"At most {len(MODEL_COLORS)} models get distinct colors; add a slot to MODEL_COLORS.")
    hit_radius = hit_radius_m
    movable = {o.id for o in spec.objects}
    series = [{"name": m, "label": m, "color": MODEL_COLORS[i], "dash": "", "kind": "model"}
              for i, m in enumerate(results)]
    series += [{"name": n, "label": REFERENCE_LABELS.get(n, n), "color": REFERENCE_STYLE.get(n, (MUTED, "4 3"))[0],
                "dash": REFERENCE_STYLE.get(n, (MUTED, "4 3"))[1], "kind": "reference"} for n in references]
    models = [s["name"] for s in series]

    per_model = {}
    for m, (records, rows) in {**results, **references}.items():
        rows = [r for r in rows if r.object_id in movable]
        summaries = summarize_visits(records, rows, move_threshold_m=move_threshold_m, hit_radius_m=hit_radius)
        by_visit = defaultdict(list)
        for r in rows:
            by_visit[r.visit_index, r.phase].append(r)
        per_model[m] = {
            "summaries": {s.visit_index: s for s in summaries},
            "rows": by_visit,
            "pooled": {**{ph: pool_visits(summaries, rows, ph) for ph in PHASES},
                       "update": pool_observation_gain(summaries)},
        }

    frames, svgs = [], []
    previous = None
    for day in days:
        moods = day.metadata.get("moods", (None,) * len(day.sessions))
        for session, mood in zip(day.sessions, moods):
            i = len(frames)
            snapshot = day.timeline.snapshot_at(session.time_minutes)
            seen = len(session.visible_cells) / len(spec.grid.cells()) if session.visible_cells else None
            metrics = {}
            overlays = []
            for m in models:
                summary = per_model[m]["summaries"].get(i)
                if summary is not None:
                    visit_rows = [*per_model[m]["rows"].get((i, "prior"), ()), *per_model[m]["rows"].get((i, "posterior"), ())]
                    metrics[m] = {ph: _phase_metrics(summary, visit_rows, ph) for ph in PHASES}
                    metrics[m]["update"] = pool_observation_gain([summary])
                for ph in PHASES:
                    overlays.append(prediction_layer(spec, per_model[m]["rows"].get((i, ph), ()), phase=ph,
                                                     hit_radius_m=hit_radius, cell=26, key=f"{m}|{ph}"))
            frames.append({
                "day": day.day_index, "time": _clock(session.time_minutes), "mood": mood,
                "color": mood_color(spec, mood) if mood is not None else MUTED,
                "seen": None if seen is None else f"{seen:.0%}", "steps": len(session.trajectory),
                "observed": sum(o.id in movable for o in session.observed_objects),
                "metrics": metrics or None,
            })
            label = "init" if i == 0 else f"visit {i}"
            svgs.append(scene_svg(spec, snapshot, caption=f"Day {day.day_index} · {_clock(session.time_minutes)} · {label}",
                                  mood=mood, session=session, previous=previous, cell=26, uid=str(i),
                                  overlays=overlays))
            previous = snapshot
    if not frames:
        raise ValueError("Supply at least one day with a session.")

    ticks = "".join(
        f'<button class="tick{" day-start" if i and f["day"] != frames[i - 1]["day"] else ""}" data-i="{i}" '
        f'style="background:{f["color"]}" title="Day {f["day"]} · {f["time"]}"></button>'
        for i, f in enumerate(frames)
    )
    total = sum(m.weight for m in spec.moods)
    persistence = (f"keeps the previous visit's mood with probability {spec.mood_persistence:g}"
                   if spec.mood_persistence else "moods drawn independently at every visit")
    data = {
        "frames": frames,
        "models": models,
        "series": series,
        "expected": expected_hit_rates(spec, hit_radius) if references else None,
        "pooled": {m: per_model[m]["pooled"] for m in models},
        "nMovable": len(spec.objects),
        "hitRadius": hit_radius,
        "moveThreshold": move_threshold_m,
        "cellM": spec.grid.cell_m,
    }
    replacements = {
        "__TITLE__": escape(spec.name),
        "__SUB__": (f"{spec.grid.width}×{spec.grid.height} cells of {spec.grid.cell_m:g} m · "
                    f"{len(days)} day(s), {len(frames)} visits · {persistence} · weights: "
                    + escape(", ".join(f"{m.id} ({m.weight / total:.0%})" for m in spec.moods))),
        "__FRAMES__": "".join(f'<div class="frame" data-i="{i}">{svg}</div>' for i, svg in enumerate(svgs)),
        "__MAX__": str(len(frames) - 1),
        "__TICKS__": ticks,
        "__MOODTABLE__": mood_table_svg(spec, cell=4),
        "__HIT__": HIT, "__MISS__": MISS,
        "__DATA__": json.dumps(to_json(data), allow_nan=False).replace("</", "<\\/"),
    }
    page = _PAGE
    for token, value in replacements.items():
        page = page.replace(token, value)
    return page


_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>gridworld · __TITLE__</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; padding: 22px 28px; background: #fbf8f1; color: #2f3a3a;
         font-family: 'Nunito', ui-rounded, 'SF Pro Rounded', system-ui, sans-serif; }
  h1 { font-size: 24px; margin: 0 0 2px; }
  h3 { font-size: 14px; margin: 0 0 8px; }
  .sub { color: #8b8f86; margin: 0 0 14px; font-size: 14px; }
  .muted { color: #8b8f86; font-weight: 500; }
  .tabs { display: flex; gap: 6px; margin-bottom: 14px; }
  .tabs button { border: 1px solid #ebe5d8; background: #fff; border-radius: 999px; padding: 6px 16px;
                 font: inherit; font-weight: 700; color: #8b8f86; cursor: pointer; }
  .tabs button.on { background: #2f3a3a; color: #fff; border-color: #2f3a3a; }
  .layout { display: flex; gap: 18px; align-items: flex-start; flex-wrap: wrap; }
  .side, .main { display: flex; flex-direction: column; gap: 14px; flex: none; }
  .main { width: 470px; }
  .side { width: 500px; }
  .side.only-ep { width: 500px; }
  .side.only-ep .card > svg { width: 100%; height: auto; }
  .card { background: #fff; border: 1px solid #ebe5d8; border-radius: 16px; padding: 14px 16px;
          box-shadow: 0 2px 10px #0000000a; }
  .frame { display: none; }
  .frame.on { display: block; }
  .frame.on .robot-path { stroke-dasharray: 1; stroke-dashoffset: 1; animation: draw var(--draw, 1.2s) ease-in-out forwards; }
  .frame.on .robot { opacity: 0; animation: pop .25s ease-out var(--draw, 1.2s) forwards; }
  @keyframes draw { to { stroke-dashoffset: 0; } }
  @keyframes pop { to { opacity: 1; } }
  body.no-anim .frame.on .robot-path, body.no-anim .frame.on .robot { animation: none; stroke-dashoffset: 0; opacity: 1; }
  body[data-tab=pred] .ep, body[data-tab=pred] .only-ep { display: none; }
  body[data-tab=episode] .pred, body[data-tab=episode] .only-pred { display: none !important; }
  body.no-moves .moves { display: none; }
  .controls { display: flex; align-items: center; gap: 8px; margin-top: 10px; }
  .ctl { border: 1px solid #ebe5d8; background: #fbf8f1; border-radius: 10px; font-size: 16px;
         width: 36px; height: 32px; cursor: pointer; color: #2f3a3a; }
  .ctl:hover { background: #f1ecdf; }
  input[type=range] { flex: 1; accent-color: #3f8f86; }
  .ticks { display: flex; gap: 2px; margin-top: 8px; }
  .tick { flex: 1; height: 12px; border: 0; border-radius: 3px; opacity: .35; cursor: pointer; padding: 0; }
  .tick.on { opacity: 1; transform: scaleY(1.5); }
  .tick.day-start { margin-left: 8px; }
  .opts { display: flex; gap: 14px; color: #8b8f86; font-size: 13px; margin-top: 10px; flex-wrap: wrap; }
  .legend { color: #8b8f86; font-size: 12px; margin-top: 10px; max-width: 460px; line-height: 1.55; }
  .seg { display: inline-flex; border: 1px solid #ebe5d8; border-radius: 10px; overflow: hidden; }
  .seg button { border: 0; background: #fff; padding: 5px 12px; font: inherit; font-size: 13px; cursor: pointer;
                color: #2f3a3a; display: inline-flex; align-items: center; gap: 6px; }
  .seg button + button { border-left: 1px solid #ebe5d8; }
  .seg button.on { background: #f1ecdf; font-weight: 800; }
  .pickers { display: flex; flex-direction: column; gap: 8px; }
  .pickers .row { display: flex; gap: 10px; align-items: center; font-size: 13px; }
  .pickers .row .k { width: 52px; color: #8b8f86; }
  .key { display: inline-block; width: 14px; height: 0; border-top: 2px solid; vertical-align: middle; }
  table.metrics { border-collapse: collapse; width: 100%; font-size: 13px; font-variant-numeric: tabular-nums; }
  table.metrics th { text-align: right; font-weight: 700; padding: 4px 8px; color: #2f3a3a; }
  table.metrics th:first-child, table.metrics td:first-child { text-align: left; color: #8b8f86; font-weight: 500; }
  table.metrics td { text-align: right; padding: 4px 8px; border-top: 1px solid #f1ecdf; }
  table.metrics td.sel, table.metrics th.sel { background: #fbf8f1; }
  table.metrics .group td { color: #2f3a3a; font-weight: 800; padding-top: 10px; border-top: 0; }
  .small { color: #8b8f86; font-size: 11px; }
  .note { color: #8b8f86; font-size: 12px; line-height: 1.5; margin-top: 8px; }
  .charts svg { display: block; overflow: visible; }
  .wide { margin-top: 18px; width: 988px; max-width: 100%; }
  .chart-head { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; margin-bottom: 8px; }
  .chart-head h3 { margin: 0; }
  .legend-row { display: flex; gap: 16px; flex-wrap: wrap; font-size: 12px; margin: 6px 0 4px; color: #2f3a3a; }
  .legend-row span { display: inline-flex; align-items: center; gap: 6px; }
  table.metrics th.ref, table.metrics td.ref { color: #8b8f86; }
  table.metrics { font-size: 12px; }
  table.metrics td:first-child { white-space: nowrap; }
  .chart-wrap { position: relative; }
  .tip { position: absolute; pointer-events: none; background: #fff; border: 1px solid #ebe5d8; border-radius: 10px;
         padding: 6px 10px; font-size: 12px; box-shadow: 0 4px 14px #00000014; display: none; white-space: nowrap; z-index: 2; }
  .tip .t { color: #8b8f86; margin-bottom: 2px; }
  .tip .r { display: flex; gap: 6px; align-items: center; }
  .info { display: grid; grid-template-columns: max-content 1fr; gap: 6px 18px; font-size: 14px; }
  .info .k { color: #8b8f86; }
  .info .v { font-weight: 800; }
  .chip { color: #fff; border-radius: 9px; padding: 1px 9px; font-size: 13px; }
  .mood-row { transition: opacity .25s; }
  .badge { display: inline-block; width: 15px; height: 15px; border-radius: 50%; color: #fff; font-size: 10px;
           font-weight: 800; text-align: center; line-height: 15px; vertical-align: middle; }
</style></head><body data-tab="pred">
<h1>🏠 gridworld · __TITLE__</h1>
<p class="sub">__SUB__</p>
<div class="tabs">
  <button data-tab="pred" class="on">Predictions</button>
  <button data-tab="episode">Episode</button>
</div>
<div class="layout">
  <div class="main">
  <div class="card">
    <div id="stage">__FRAMES__</div>
    <div class="controls">
      <button class="ctl" id="prev" title="previous (←)">‹</button>
      <button class="ctl" id="play" title="play / pause (space)">▶</button>
      <button class="ctl" id="next" title="next (→)">›</button>
      <input type="range" id="scrub" min="0" max="__MAX__" value="0" aria-label="visit">
    </div>
    <div class="ticks">__TICKS__</div>
    <div class="opts">
      <label class="only-ep"><input type="checkbox" id="moves" checked> show moves since last visit</label>
      <label><input type="checkbox" id="anim" checked> animate robot</label>
      <label>speed <select id="speed"><option value="2600">slow</option><option value="1700" selected>normal</option>
        <option value="900">fast</option></select></label>
    </div>
    <div class="legend only-pred">Dashed tokens are the selected model's best guess for each object it did not see
      (or, before the visit, for every object): <span class="badge" style="background:__HIT__">✓</span> right cell,
      <span class="badge" style="background:__MISS__">✗</span> wrong, with a red dashed line to where the object really
      is. Dots are its 2nd and 3rd guesses (darker = more confident). Hatched cells went unseen this visit.</div>
    <div class="legend only-ep">Ticks are colored by mood; gaps separate days. The teal line is the robot's path from the
      white dot to 🤖; hatched cells went unseen, and faded objects in them are ground truth the robot missed. Dashed
      arrows run from where each object was at the previous visit.</div>
  </div>
  </div>

  <div class="side only-pred">
    <div class="card pickers">
      <div class="row"><span class="k">model</span><span class="seg" id="model-seg"></span></div>
      <div class="row" id="ref-row"><span class="k">oracle</span><span class="seg" id="ref-seg"></span></div>
      <div class="row"><span class="k">phase</span><span class="seg" id="phase-seg">
        <button data-phase="posterior" class="on">after visit · unseen objects</button>
        <button data-phase="prior">before visit · all objects</button></span></div>
    </div>
    <div class="card">
      <h3 id="m-title"></h3>
      <table class="metrics" id="m-table"></table>
      <div class="note" id="m-note"></div>
    </div>
  </div>

  <div class="side only-ep">
    <div class="card">
      <div class="info">
        <span class="k">day</span><span class="v" id="i-day"></span>
        <span class="k">time</span><span class="v" id="i-time"></span>
        <span class="k">visit</span><span class="v" id="i-visit"></span>
        <span class="k">mood</span><span class="v" id="i-mood"></span>
        <span class="k">cells seen</span><span class="v" id="i-seen"></span>
        <span class="k">objects seen</span><span class="v" id="i-obs"></span>
      </div>
    </div>
    <div class="card">__MOODTABLE__</div>
  </div>
</div>
<div class="card charts only-pred wide">
  <div class="chart-head">
    <h3>Over the replay</h3>
    <select id="metric-sel" aria-label="metric">
      <optgroup label="Location">
        <option value="hit1" selected>accuracy (Hit@1)</option><option value="hit3">Hit@3</option>
        <option value="hit5">Hit@5</option><option value="error">median error (m)</option>
        <option value="error_mean">mean error (m)</option><option value="f1">movement F1</option></optgroup>
      <optgroup label="Probability (nats per object)">
        <option value="nll">marginal NLL</option><option value="joint">joint NLL, hidden objects</option>
        <option value="joint_gain">joint gain vs. independent marginals</option></optgroup>
      <optgroup label="Observation update (same hidden objects)">
        <option value="upd_hit1">Hit@1 change</option><option value="upd_hit3">Hit@3 change</option>
        <option value="upd_hit5">Hit@5 change</option><option value="upd_nll">marginal NLL reduction</option>
        <option value="upd_joint">joint NLL reduction</option></optgroup>
    </select>
    <span class="seg" id="mode-seg">
      <button data-mode="cum" class="on">cumulative</button>
      <button data-mode="window">trailing</button>
      <button data-mode="visit">per visit</button></span>
    <label class="muted small" id="win-label">window <input type="number" id="win" min="1" value="10"
      style="width:48px"> visits</label>
    <span class="muted small" id="c-phase"></span>
  </div>
  <div class="legend-row" id="c-legend"></div>
  <div class="chart-wrap"><svg id="c-main" width="952" height="320"></svg><div class="tip" id="tip-main"></div></div>
  <div class="note" id="c-note"></div>
</div>
<script>
const D = __DATA__;
const frames = D.frames, models = D.models;
const els = [...document.querySelectorAll('.frame')];
const ticks = [...document.querySelectorAll('.tick')];
const scrub = document.getElementById('scrub');
const playBtn = document.getElementById('play');
let current = -1, timer = null, model = models[0], phase = 'posterior';
const $ = id => document.getElementById(id);
const pct = v => v === null || v === undefined ? '–' : Math.round(v * 100) + '%';
const num = v => v === null || v === undefined ? '–' : v === 'inf' ? '∞' : v.toFixed(2);
const spct = v => v === null || v === undefined ? '–' : (v > 0 ? '+' : v < 0 ? '−' : '±') + Math.abs(Math.round(v * 100)) + ' pts';
// Losses (LossTotals): '∞' = zero probability, 'n/a' = the model cannot score, '–' = nothing to score.
const STATUS_TEXT = {infinite: '∞', unsupported: 'n/a', no_targets: '–', invalid: 'invalid'};
const loss = t => !t ? 'n/a' : t.status === 'ok' ? t.mean.toFixed(2) : STATUS_TEXT[t.status];
const lossTitle = t => !t ? 'not recorded in this run' : `${t.objects} object(s) in ${t.examples} example(s): ` +
  `${t.finite_examples} finite, ${t.infinite} zero-probability, ${t.unsupported} unsupported, ${t.invalid} invalid`;
// Gains (GainTotals): the finite-pair mean, marked † when some pairs were left out (see the tooltip).
function gainText(g) {
  if (!g || !g.pairs) return '–';
  if (g.unavailable === g.pairs) return 'n/a';
  if (!g.finite_pairs) return g.undefined || (g.positive_infinite && g.negative_infinite) ? 'undefined'
                              : g.positive_infinite ? '+∞' : '−∞';
  const left = g.pairs - g.finite_pairs;
  return (g.finite_mean > 0 ? '+' : '') + g.finite_mean.toFixed(2) + (left ? ' †' : '');
}
const gainTitle = g => !g ? 'not recorded in this run' : `finite-pair mean over ${g.finite_pairs} of ${g.pairs} pair(s) ` +
  `(${g.finite_objects} objects); left out: ${g.positive_infinite} +∞, ${g.negative_infinite} −∞, ` +
  `${g.undefined} undefined (∞ − ∞), ${g.unavailable} unavailable`;

function el(tag, attrs = {}, text) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
}

// ---- pickers ----
const S = Object.fromEntries(D.series.map(x => [x.name, x]));
function lineKey(name) {  // A short stroke of the series' color and dash: identity is never color alone.
  const k = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  k.setAttribute('width', 22); k.setAttribute('height', 8);
  const l = document.createElementNS('http://www.w3.org/2000/svg', 'line');
  for (const [a, v] of Object.entries({x1: 1, x2: 21, y1: 4, y2: 4, stroke: S[name].color, 'stroke-width': 2,
                                        'stroke-dasharray': S[name].dash || 'none'})) l.setAttribute(a, v);
  k.append(l); return k;
}
models.forEach(m => {
  const b = el('button', {'data-model': m, title: S[m].label});
  b.append(lineKey(m), document.createTextNode(S[m].kind === 'reference' ? m.replace('-', ' ') : m));
  b.onclick = () => { model = m; refresh(); writeHash(); };
  $(S[m].kind === 'reference' ? 'ref-seg' : 'model-seg').append(b);
});
if (!D.series.some(x => x.kind === 'reference')) $('ref-row').style.display = 'none';
document.querySelectorAll('#phase-seg button').forEach(b => b.onclick = () => { phase = b.dataset.phase; refresh(); writeHash(); });
function setTab(tab) {
  document.body.dataset.tab = tab;
  document.querySelectorAll('.tabs button').forEach(x => x.classList.toggle('on', x.dataset.tab === tab));
}
document.querySelectorAll('.tabs button').forEach(b => b.onclick = () => { setTab(b.dataset.tab); writeHash(); });

// ---- metrics table ----
// [label, text(x), title(x)]; x = {p: this phase's metrics, u: the observation update}. No getter = group header.
const tpfp = x => `TP ${x.p.tp} · FP ${x.p.fp} · FN ${x.p.fn}`;
const J = (x, k) => x.p.joint ? x.p.joint[k] : undefined;
const ROWS = [
  ['Movement'],
  ['precision', x => pct(x.p.precision), tpfp], ['recall', x => pct(x.p.recall), tpfp], ['F1', x => pct(x.p.f1), tpfp],
  ['Location'],
  ['accuracy (Hit@1)', x => pct(x.p.hit1)], ['Hit@3', x => pct(x.p.hit3)], ['Hit@5', x => pct(x.p.hit5)],
  ['median error (m)', x => num(x.p.error)], ['mean error (m)', x => num(x.p.error_mean)],
  ['movers: Hit@1', x => pct(x.p.mover_hit1)], ['objects scored', x => String(x.p.n)],
  ['of which moved', x => String(x.p.movers)], ['with a prediction', x => pct(x.p.coverage)],
  ['Probability · nats per object'],
  ['marginal NLL', x => loss(x.p.nll), x => lossTitle(x.p.nll)],
  ['joint NLL · hidden objects', x => loss(J(x, 'joint')), x => lossTitle(J(x, 'joint'))],
  ['product of its marginals', x => loss(J(x, 'factorized')), x => lossTitle(J(x, 'factorized'))],
  ['joint gain (product − joint)', x => gainText(J(x, 'gain')), x => gainTitle(J(x, 'gain'))],
  ['hidden objects · visits', x => J(x, 'joint') ? `${J(x, 'joint').objects} · ${J(x, 'joint').examples}` : 'n/a'],
  ['Observation update · after − before'],
  ['Hit@1 change', x => spct(x.u && x.u.hit1_delta)], ['Hit@3 change', x => spct(x.u && x.u.hit3_delta)],
  ['Hit@5 change', x => spct(x.u && x.u.hit5_delta)],
  ['marginal NLL reduction', x => gainText(x.u && x.u.marginal_nll_reduction),
   x => gainTitle(x.u && x.u.marginal_nll_reduction)],
  ['joint NLL reduction', x => gainText(x.u && x.u.joint_nll_reduction), x => gainTitle(x.u && x.u.joint_nll_reduction)],
  ['paired hidden objects', x => x.u ? String(x.u.paired) : 'n/a'],
];
function metricsTable(get) {
  const t = $('m-table'); t.textContent = '';
  const head = el('tr'); head.append(el('th', {}, ''));
  models.forEach(m => {
    const th = el('th', {class: (m === model ? 'sel ' : '') + (S[m].kind === 'reference' ? 'ref' : ''), title: S[m].label});
    th.append(lineKey(m), el('br'), document.createTextNode(S[m].kind === 'reference' ? m.replace('-', ' ') : m));
    head.append(th);
  });
  t.append(head);
  for (const [label, text, title] of ROWS) {
    const tr = el('tr', text ? {} : {class: 'group'});
    tr.append(el('td', {}, label));
    models.forEach(m => {
      const x = text ? get(m) : null;
      const td = el('td', {class: (m === model ? 'sel ' : '') + (S[m].kind === 'reference' ? 'ref' : '')},
                    text ? (x && x.p ? text(x) : '–') : '');
      if (title && x && x.p) td.title = title(x);
      tr.append(td);
    });
    t.append(tr);
  }
}

// ---- chart ----
let metric = 'hit1', mode = 'cum';
// Each metric pools a run of visits from its underlying counts, never by averaging per-visit rates:
// agg(list of {p, u}) -> {v: number or null, n: sample count, note}.
const sum = (xs, f) => xs.reduce((a, x) => a + (f(x) || 0), 0);
const median = a => { if (!a.length) return null; const b = [...a].sort((x, y) => x - y), h = b.length >> 1;
                      return b.length % 2 ? b[h] : (b[h - 1] + b[h]) / 2; };
function lossAgg(ts) {
  ts = ts.filter(Boolean);
  const t = Object.fromEntries(['examples', 'objects', 'finite_objects', 'finite_sum', 'infinite', 'unsupported', 'invalid']
                                 .map(k => [k, sum(ts, x => x[k])]));
  const note = t.infinite ? `${t.infinite} zero-probability (∞)` : t.invalid ? `${t.invalid} invalid` : '';
  if (!t.examples) return {v: null, n: 0, note: ts.length ? 'no targets' : 'not recorded'};
  if (t.unsupported === t.examples) return {v: null, n: 0, note: 'unsupported'};
  return {v: t.infinite || t.invalid ? null : t.finite_sum / t.finite_objects, n: t.objects - t.unsupported, note,
          inf: !!t.infinite && !t.invalid};
}
function gainAgg(gs) {
  gs = gs.filter(Boolean);
  const g = Object.fromEntries(['pairs', 'finite_pairs', 'finite_objects', 'finite_sum', 'positive_infinite',
                                'negative_infinite', 'undefined', 'unavailable'].map(k => [k, sum(gs, x => x[k])]));
  const left = g.pairs - g.finite_pairs;
  const note = left ? `finite pairs only; left out ${g.positive_infinite} +∞, ${g.negative_infinite} −∞, ` +
                      `${g.undefined} undefined, ${g.unavailable} n/a` : '';
  return {v: g.finite_objects ? g.finite_sum / g.finite_objects : null, n: g.finite_objects, note};
}
const rateAgg = (xs, k) => { const n = sum(xs, x => x.p.n); return {v: n ? sum(xs, x => x.p.hits[k]) / n : null, n}; };
const netAgg = (xs, k) => { const n = sum(xs, x => x.u && x.u.paired); return {v: n ? sum(xs, x => x.u[`hit${k}_net`]) / n : null, n}; };
const METRICS = {
  hit1: {label: 'Hit@1', fmt: pct, unit: 'rate', agg: xs => rateAgg(xs, '1')},
  hit3: {label: 'Hit@3', fmt: pct, unit: 'rate', agg: xs => rateAgg(xs, '3')},
  hit5: {label: 'Hit@5', fmt: pct, unit: 'rate', agg: xs => rateAgg(xs, '5')},
  error: {label: 'median error (m)', fmt: num, agg: xs => { const e = xs.flatMap(x => x.p.errors || []);
                                                            return {v: median(e), n: e.length}; }},
  error_mean: {label: 'mean error (m)', fmt: num, agg: xs => { const e = xs.flatMap(x => x.p.errors || []);
                                                               return {v: e.length ? sum(e, y => y) / e.length : null, n: e.length}; }},
  f1: {label: 'movement F1', fmt: pct, unit: 'rate', agg: xs => {
    const tp = sum(xs, x => x.p.tp), fp = sum(xs, x => x.p.fp), fn = sum(xs, x => x.p.fn);
    return {v: 2 * tp + fp + fn ? 2 * tp / (2 * tp + fp + fn) : null, n: tp + fp + fn}; }},
  nll: {label: 'marginal NLL', fmt: num, agg: xs => lossAgg(xs.map(x => x.p.nll))},
  joint: {label: 'joint NLL per hidden object', fmt: num, agg: xs => lossAgg(xs.map(x => x.p.joint && x.p.joint.joint))},
  joint_gain: {label: 'joint gain (nats/object)', fmt: num, signed: true,
               agg: xs => gainAgg(xs.map(x => x.p.joint && x.p.joint.gain))},
  upd_hit1: {label: 'Hit@1 change', fmt: spct, unit: 'delta', update: true, agg: xs => netAgg(xs, 1)},
  upd_hit3: {label: 'Hit@3 change', fmt: spct, unit: 'delta', update: true, agg: xs => netAgg(xs, 3)},
  upd_hit5: {label: 'Hit@5 change', fmt: spct, unit: 'delta', update: true, agg: xs => netAgg(xs, 5)},
  upd_nll: {label: 'marginal NLL reduction', fmt: num, signed: true, update: true,
            agg: xs => gainAgg(xs.map(x => x.u && x.u.marginal_nll_reduction))},
  upd_joint: {label: 'joint NLL reduction', fmt: num, signed: true, update: true,
              agg: xs => gainAgg(xs.map(x => x.u && x.u.joint_nll_reduction))},
};
let yLo = 0, yHi = 1;
const W = 952, H = 320, L = 44, R = 210, T = 12, B = 30;
const scored = frames.map((f, i) => i).filter(i => frames[i].metrics);
const xOf = i => L + (scored.length < 2 ? 0.5 : (i - scored[0]) / (scored[scored.length - 1] - scored[0])) * (W - L - R);
const yOf = v => T + (1 - (v - yLo) / (yHi - yLo)) * (H - T - B);
const NS = 'http://www.w3.org/2000/svg';
function s(tag, attrs, text) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
}
const at = (i, m) => { const f = frames[i]; return f.metrics && f.metrics[m] ? {p: f.metrics[m][phase], u: f.metrics[m].update} : null; };
const windowSize = () => Math.max(1, parseInt($('win').value) || 10);
function seriesStats(m) {
  // Per visit: the visit alone. Cumulative: every scored visit so far. Trailing: the last N scored visits.
  // Each point pools the visits' underlying successes, losses and denominators (METRICS[...].agg).
  const out = new Map(), agg = METRICS[metric].agg;
  scored.forEach((i, j) => {
    if (!at(i, m)) return;
    const from = mode === 'cum' ? 0 : mode === 'visit' ? j : Math.max(0, j - windowSize() + 1);
    out.set(i, agg(scored.slice(from, j + 1).map(k => at(k, m)).filter(Boolean)));
  });
  return out;
}
function seriesValues(m) { return new Map([...seriesStats(m)].map(([i, r]) => [i, r.v])); }
function drawChart() {
  const svg = $('c-main'); svg.textContent = '';
  const M = METRICS[metric];
  const stats = Object.fromEntries(D.series.map(sr => [sr.name, seriesStats(sr.name)]));
  if (M.unit === 'rate') { yLo = 0; yHi = 1; }
  else {
    const vs = Object.values(stats).flatMap(st => [...st.values()].map(r => r.v)).filter(v => v !== null && isFinite(v));
    yLo = Math.min(0, ...vs); yHi = Math.max(M.unit === 'delta' ? 0.05 : 0, ...vs);
    if (M.unit === 'delta') { const a = Math.max(Math.abs(yLo), Math.abs(yHi)); yLo = -a; yHi = a; }
    if (yHi - yLo < 1e-9) yHi = yLo + 1;
  }
  for (let q = 0; q <= 4; q++) {
    const g = yLo + (yHi - yLo) * q / 4;
    svg.append(s('line', {x1: L, x2: W - R, y1: yOf(g), y2: yOf(g), stroke: Math.abs(g) < 1e-9 && yLo < 0 ? '#d8d0c0' : '#f1ecdf'}));
    svg.append(s('text', {x: L - 8, y: yOf(g) + 4, 'text-anchor': 'end', 'font-size': 11, fill: '#8b8f86'},
                 M.unit ? pct(g) : g.toFixed(2)));
  }
  scored.forEach((i, j) => {
    const newDay = j === 0 || frames[i].day !== frames[scored[j - 1]].day;
    if (!newDay) return;
    const x = j ? (xOf(i) + xOf(scored[j - 1])) / 2 : L;
    if (j) svg.append(s('line', {x1: x, x2: x, y1: T, y2: H - B, stroke: '#ebe5d8', 'stroke-dasharray': '2 3'}));
    svg.append(s('text', {x: x + 4, y: H - 10, 'font-size': 11, fill: '#8b8f86'}, 'day ' + frames[i].day));
  });
  svg.append(s('text', {x: W - R, y: H - 10, 'text-anchor': 'end', 'font-size': 11, fill: '#8b8f86'}, 'visit →'));
  svg.append(s('line', {class: 'cur', x1: 0, x2: 0, y1: T, y2: H - B, stroke: '#2f3a3a', 'stroke-width': 1, opacity: .35}));
  const ends = [];
  // References under the models, so the baselines read on top of their ceilings.
  [...D.series].sort((a, b) => (a.kind === 'reference' ? 0 : 1) - (b.kind === 'reference' ? 0 : 1)).forEach(sr => {
    const vals = seriesValues(sr.name);
    let d = '', pen = false;
    for (const i of scored) {
      const v = vals.get(i);
      if (v === null || v === undefined) { pen = false; continue; }
      d += (pen ? 'L' : 'M') + xOf(i).toFixed(1) + ' ' + yOf(v).toFixed(1); pen = true;
    }
    const strong = sr.name === model;
    svg.append(s('path', {d, fill: 'none', stroke: sr.color, 'stroke-width': strong ? 3 : 2, 'stroke-linejoin': 'round',
                          'stroke-dasharray': sr.dash || 'none', opacity: sr.kind === 'reference' ? 0.9 : 1}));
    if (sr.kind === 'model') for (const [i, v] of vals) {
      if (v === null || v === undefined) continue;
      svg.append(s('circle', {cx: xOf(i), cy: yOf(v), r: strong ? 4.5 : 3.5, fill: sr.color, stroke: '#fff', 'stroke-width': 2}));
    }
    const last = [...vals].reverse().find(([, v]) => v !== null && v !== undefined);
    if (last) ends.push({sr, y: yOf(last[1]), v: last[1]});
  });
  ends.sort((a, b) => a.y - b.y);
  ends.forEach((e, j) => { if (j && e.y - ends[j - 1].y < 15) e.y = ends[j - 1].y + 15; });
  ends.forEach(e => {
    svg.append(s('line', {x1: W - R + 6, x2: W - R + 24, y1: e.y, y2: e.y, stroke: e.sr.color, 'stroke-width': 2,
                          'stroke-dasharray': e.sr.dash || 'none'}));
    svg.append(s('text', {x: W - R + 30, y: e.y + 4, 'font-size': 12, fill: '#2f3a3a'},
                 `${M.fmt(e.v)} ${e.sr.kind === 'reference' ? e.sr.label.replace('oracle: ', '') : e.sr.label}`));
  });
  svg.append(s('line', {class: 'hair', x1: 0, x2: 0, y1: T, y2: H - B, stroke: '#8b8f86', 'stroke-width': 1,
                        visibility: 'hidden'}));
  const all = stats;
  const hit = s('rect', {x: L - 10, y: 0, width: W - L - R + 20, height: H, fill: 'transparent', style: 'cursor:pointer'});
  const tip = $('tip-main');
  const nearest = ev => {
    const x = ev.clientX - svg.getBoundingClientRect().left;
    return scored.reduce((a, b) => Math.abs(xOf(b) - x) < Math.abs(xOf(a) - x) ? b : a);
  };
  hit.addEventListener('pointermove', ev => {
    const i = nearest(ev), hair = svg.querySelector('.hair');
    hair.setAttribute('x1', xOf(i)); hair.setAttribute('x2', xOf(i)); hair.setAttribute('visibility', 'visible');
    tip.textContent = '';
    tip.append(el('div', {class: 't'}, `visit ${i} · day ${frames[i].day} · ${frames[i].time}` +
                                       (mode === 'cum' ? ' · pooled so far' : mode === 'window' ? ` · last ${windowSize()} visits` : '')));
    D.series.forEach(sr => {
      const st = all[sr.name].get(i), r = el('div', {class: 'r'});
      const text = !st ? '–' : st.v !== null ? M.fmt(st.v) : st.inf ? '∞' : (st.note || '–');
      r.append(lineKey(sr.name), el('b', {}, text),
               el('span', {class: 'muted'}, `${sr.label}${st ? ` · n=${st.n}` : ''}${st && st.note && st.v !== null ? ' · ' + st.note : ''}`));
      tip.append(r);
    });
    tip.style.display = 'block';
    tip.style.left = Math.min(xOf(i) + 14, W - tip.offsetWidth) + 'px'; tip.style.top = '8px';
  });
  hit.addEventListener('pointerleave', () => { svg.querySelector('.hair').setAttribute('visibility', 'hidden');
                                               tip.style.display = 'none'; });
  hit.addEventListener('click', ev => show(nearest(ev)));
  svg.append(hit);
}
function markCharts() {
  const cur = $('c-main').querySelector('.cur'); if (!cur) return;
  const on = frames[current] && frames[current].metrics;
  cur.setAttribute('visibility', on ? 'visible' : 'hidden');
  if (on) { cur.setAttribute('x1', xOf(current)); cur.setAttribute('x2', xOf(current)); }
}
const METRIC_NOTES = {
  nll: "−log P(true cell) under the model's own cell probabilities, per object; only models that score probabilities have it (n/a otherwise). ",
  joint: 'The hidden objects (scored, not seen this visit) scored together, per hidden object. Visits with nothing hidden are not examples. ',
  joint_gain: "Product of the model's own marginals minus its joint NLL, nats per hidden object, over finite pairs only: positive means modelling the arrangement helped. Read it next to the joint NLL. ",
  upd_hit1: '', upd_hit3: '', upd_hit5: '',
  upd_nll: 'Prior minus posterior NLL on the same hidden objects (finite pairs only). ',
  upd_joint: 'Prior minus posterior joint NLL on the same hidden subset (finite pairs only). ',
};
function chartNote() {
  const e = D.expected, M = METRICS[metric];
  let text = mode === 'cum'
    ? 'Cumulative: each point pools every scored visit up to it, so visits with nothing to score add nothing. '
    : mode === 'window' ? `Trailing: each point pools the last ${windowSize()} scored visits. `
    : 'Per visit: gaps are visits with nothing to score (e.g. every object seen). ';
  text += 'Points pool the underlying counts and losses, not per-visit averages; the tooltip gives the sample count n. ';
  if (M.update) text += 'Observation-update gain: after minus before on the same hidden objects; it mixes what empty ' +
                        'searched cells say with what seen objects say about the rest, and does not separate them. ';
  text += METRIC_NOTES[metric] || '';
  text += 'Gaps also mark ∞ (zero probability on the truth) and unavailable values: hover for which. ';
  text += 'The dashed line is the oracle: it is told the true mood and guesses the most likely cells under it, so ' +
          'it is the ceiling for any model. ';
  if (e && (metric === 'hit1' || metric === 'hit3'))
    text += `Its expected ${metric === 'hit1' ? 'Hit@1' : 'Hit@3'} over all objects is ${pct(e['knows-mood'][metric])}. `;
  if (metric === 'f1') text += 'Movement F1 saturates whenever objects move at most visits: read it with Hit@K.';
  $('c-note').textContent = text;
}
$('metric-sel').onchange = e => { metric = e.target.value; refresh(); };
$('win').oninput = () => refresh();
document.querySelectorAll('#mode-seg button').forEach(b => b.onclick = () => { mode = b.dataset.mode; refresh(); });

// ---- frame + panels ----
function refreshPanels() {
  const f = frames[current];
  const phaseText = phase === 'posterior' ? 'after the visit, objects it did not see' : 'before the visit, every object';
  if (f.metrics) {
    $('m-title').textContent = `Visit ${current} · ${phaseText}`;
    metricsTable(m => f.metrics[m] ? {p: f.metrics[m][phase], u: f.metrics[m].update} : null);
  } else {
    $('m-title').textContent = 'Visit 0 is the initialization: not scored. Pooled over all visits:';
    metricsTable(m => ({p: D.pooled[m][phase], u: D.pooled[m].update}));
  }
  $('m-note').textContent = `The grey column is the oracle (see the chart below). Movement: an object counts as moved when it is more than ${D.moveThreshold} m from where it ` +
    `was last seen; a model predicts a move when its top guess is. Accuracy: top guess within ${D.hitRadius} m ` +
    `(${D.hitRadius < D.cellM ? 'the exact cell' : 'about ' + Math.round(D.hitRadius / D.cellM) + ' cells away'}). ` +
    `Furniture is not scored. NLLs are in nats per object over the model's own grid cells: ∞ = it gave the truth ` +
    `zero probability, n/a = it does not score probabilities, † = a finite-pair mean with pairs left out (hover). ` +
    `The observation-update rows compare after with before on the same hidden objects, in either phase. Pooled over all visits: ` +
    models.map(m => `${m} F1 ${pct(D.pooled[m][phase].f1)}, Hit@1 ${pct(D.pooled[m][phase].hit1)}`).join(' · ') + '.';
  const i = current;
  $('i-day').textContent = f.day; $('i-time').textContent = f.time;
  $('i-visit').textContent = i === 0 ? '0 (init)' : i;
  $('i-mood').textContent = '';
  if (f.mood !== null) $('i-mood').append(el('span', {class: 'chip', style: `background:${f.color}`}, 'Mood ' + f.mood));
  else $('i-mood').textContent = '–';
  $('i-seen').textContent = f.seen === null ? '–' : `${f.seen} in ${f.steps} steps`;
  $('i-obs').textContent = `${f.observed} of ${D.nMovable}`;
  document.querySelectorAll('.mood-row').forEach(r => r.setAttribute('opacity', r.dataset.mood === f.mood ? 0.12 : 0));
}
function refresh() {
  document.querySelectorAll('#model-seg button, #ref-seg button').forEach(b => b.classList.toggle('on', b.dataset.model === model));
  document.querySelectorAll('#phase-seg button').forEach(b => b.classList.toggle('on', b.dataset.phase === phase));
  const keyOn = `${model}|${phase}`;
  document.querySelectorAll('.pred').forEach(g => g.style.display = g.dataset.key === keyOn ? '' : 'none');
  $('metric-sel').value = metric;
  document.querySelectorAll('#mode-seg button').forEach(b => b.classList.toggle('on', b.dataset.mode === mode));
  $('win-label').style.display = mode === 'window' ? '' : 'none';
  $('c-phase').textContent = METRICS[metric].update ? 'before → after each visit · same hidden objects'
    : metric === 'joint' || metric === 'joint_gain'
    ? (phase === 'posterior' ? 'after each visit' : 'before each visit') + ' · objects it did not see, together'
    : phase === 'posterior' ? 'after each visit · objects it did not see' : 'before each visit · every object';
  $('c-legend').textContent = '';
  D.series.forEach(sr => { const sp = el('span'); sp.append(lineKey(sr.name), document.createTextNode(sr.label));
                           $('c-legend').append(sp); });
  if (scored.length) drawChart();
  chartNote();
  if (current >= 0) { refreshPanels(); markCharts(); }
}
function show(i) {
  i = Math.max(0, Math.min(frames.length - 1, i));
  if (i === current) return;
  if (current >= 0) { els[current].classList.remove('on'); ticks[current].classList.remove('on'); }
  current = i;
  void els[i].offsetWidth;  // Restart the arrival animation.
  els[i].classList.add('on'); ticks[i].classList.add('on');
  scrub.value = i;
  refreshPanels(); markCharts(); writeHash();
}
function writeHash() {
  if (current >= 0) history.replaceState(null, '', `#${current}/${model}/${phase}/${document.body.dataset.tab}`);
}
const interval = () => +$('speed').value;
const setDraw = () => document.body.style.setProperty('--draw', (interval() * 0.6 / 1000) + 's');
function play() {
  if (timer) { clearInterval(timer); timer = null; playBtn.textContent = '▶'; return; }
  if (current === frames.length - 1) show(0);
  playBtn.textContent = '⏸';
  timer = setInterval(() => { if (current === frames.length - 1) play(); else show(current + 1); }, interval());
}
scrub.addEventListener('input', () => show(+scrub.value));
ticks.forEach(t => t.addEventListener('click', () => show(+t.dataset.i)));
$('prev').onclick = () => show(current - 1);
$('next').onclick = () => show(current + 1);
playBtn.onclick = play;
$('moves').onchange = e => document.body.classList.toggle('no-moves', !e.target.checked);
$('anim').onchange = e => document.body.classList.toggle('no-anim', !e.target.checked);
$('speed').onchange = () => { setDraw(); if (timer) { play(); play(); } };
document.addEventListener('keydown', e => {
  if (e.target.tagName === 'SELECT') return;
  if (e.key === 'ArrowRight') show(current + 1);
  else if (e.key === 'ArrowLeft') show(current - 1);
  else if (e.key === ' ') { e.preventDefault(); play(); }
});
function readHash() {  // #5/histogram/prior/pred opens that view; trailing parts are optional.
  const [i, m, ph, tab] = location.hash.slice(1).split('/');
  if (tab === 'pred' || tab === 'episode') setTab(tab);
  if (models.includes(m)) model = m;
  if (ph === 'prior' || ph === 'posterior') phase = ph;
  return parseInt(i) || 0;
}
window.addEventListener('hashchange', () => { const i = readHash(); refresh(); show(i); });
const start = readHash();
setDraw();
refresh();
show(start);
</script>
</body></html>
"""
