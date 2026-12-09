"""Dependency-free SVG/HTML pictures of a gridworld spec and its generated days.

``mood_table_svg`` draws P(cell | mood, object) as one heatmap per mood and
object. ``scene_svg`` draws one snapshot: rooms, doors, furniture and
objects, plus a visit's trajectory with the cells it did not see fogged. ``render_gridworld_html`` puts both
on one page for a run of replay days.

Icons and colors are looked up by object id, then label, so a new spec still
renders; add entries to OBJECT_STYLE and ROOM_COLORS to dress it up.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Sequence
from html import escape

from ..datasets.gridworld import GridworldSpec, cell_of
from ..datasets.timeline import Snapshot
from ..evaluation.records import ReplayDay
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
) -> str:
    """One snapshot, optionally with the visit that observed it.

    A trajectory session draws its path, ending at the robot, and fogs the
    cells it did not see; a room-level session fogs the rooms it skipped.
    With ``previous``, a dashed arrow runs from each moved object's earlier cell.
    Give each SVG on one page its own ``uid``: browsers do not draw patterns or
    markers whose definition sits in a hidden SVG.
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
        parts.append(f'<rect x="{width - pad - chip_w}" y="7" width="{chip_w}" height="20" rx="10" fill="{color}"/>')
        parts.append(_text(width - pad - chip_w / 2, 21, f"Mood {mood}", size=11, weight=800, fill="#fff",
                           anchor="middle"))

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
        parts.append(f'<g class="moves">{"".join(arrows)}</g>')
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

    for room in spec.rooms:
        r = room.rect
        parts.append(_text(r.x * cell + 5, r.y * cell + 12, room.id.replace("_", " "), size=9, weight=700, fill=MUTED,
                           extra='letter-spacing="0.6"'))
    parts.append("</g></svg>")
    return "".join(parts)


def _clock(minutes: float) -> str:
    hours, mins = divmod(round(minutes), 60)
    return f"{hours:02d}:{mins:02d}"


def render_gridworld_html(spec: GridworldSpec, days: Sequence[ReplayDay]) -> str:
    """An interactive player: scrub, step or play through every visit of every day.

    Each frame is one visit's scene, pre-rendered with ``scene_svg``. The robot's
    path animates on arrival, dashed arrows show where objects moved from since
    the previous visit, and the current mood's row lights up in the mood table.
    Keys: left/right step, space plays; ``#N`` in the URL opens visit N.
    """
    frames, svgs = [], []
    previous = None
    for day in days:
        moods = day.metadata.get("moods", (None,) * len(day.sessions))
        for session, mood in zip(day.sessions, moods):
            snapshot = day.timeline.snapshot_at(session.time_minutes)
            seen = len(session.visible_cells) / len(spec.grid.cells()) if session.visible_cells else None
            frames.append({
                "day": day.day_index,
                "time": _clock(session.time_minutes),
                "mood": mood,
                "color": mood_color(spec, mood) if mood is not None else MUTED,
                "seen": None if seen is None else f"{seen:.0%}",
                "steps": len(session.trajectory),
                "observed": len([o for o in session.observed_objects if o.id in {m.id for m in spec.objects}]),
            })
            svgs.append(scene_svg(spec, snapshot, mood=mood, session=session, previous=previous, cell=26, uid=str(len(svgs))))
            previous = snapshot
    if not frames:
        raise ValueError("Supply at least one day with a session.")

    ticks = "".join(
        f'<button class="tick{" day-start" if i and f["day"] != frames[i - 1]["day"] else ""}" data-i="{i}" '
        f'style="background:{f["color"]}" title="Day {f["day"]} · {f["time"]}"></button>'
        for i, f in enumerate(frames)
    )
    frame_divs = "".join(f'<div class="frame" data-i="{i}">{svg}</div>' for i, svg in enumerate(svgs))
    total = sum(m.weight for m in spec.moods)
    mood_text = ", ".join(f"{m.id} ({m.weight / total:.0%})" for m in spec.moods)
    frames_json = json.dumps(frames).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>gridworld · {escape(spec.name)}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 22px 28px; background: {PAPER}; color: {INK}; font-family: {FONT}; }}
  h1 {{ font-size: 24px; margin: 0 0 2px; }}
  .sub {{ color: {MUTED}; margin: 0 0 16px; font-size: 14px; }}
  .layout {{ display: flex; gap: 18px; align-items: flex-start; flex-wrap: wrap; }}
  .side {{ display: flex; flex-direction: column; gap: 16px; }}
  .card {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 16px; padding: 14px 16px;
           box-shadow: 0 2px 10px #0000000a; }}
  .frame {{ display: none; }}
  .frame.on {{ display: block; }}
  .frame.on .robot-path {{ stroke-dasharray: 1; stroke-dashoffset: 1; animation: draw var(--draw, 1.4s) ease-in-out forwards; }}
  .frame.on .robot {{ opacity: 0; animation: pop .25s ease-out var(--draw, 1.4s) forwards; }}
  .frame.on .fog {{ animation: fade .5s ease-out; }}
  body.no-moves .moves {{ display: none; }}
  body.no-anim .frame.on .robot-path, body.no-anim .frame.on .robot {{ animation: none; stroke-dashoffset: 0; opacity: 1; }}
  @keyframes draw {{ to {{ stroke-dashoffset: 0; }} }}
  @keyframes pop {{ from {{ opacity: 0; }} to {{ opacity: 1; }} }}
  @keyframes fade {{ from {{ opacity: 0; }} }}
  .controls {{ display: flex; align-items: center; gap: 10px; margin-top: 10px; }}
  .controls button.ctl {{ border: 1px solid {LINE}; background: {PAPER}; border-radius: 10px; font-size: 16px;
                          width: 38px; height: 34px; cursor: pointer; color: {INK}; }}
  .controls button.ctl:hover {{ background: #f1ecdf; }}
  input[type=range] {{ flex: 1; accent-color: {ROBOT}; }}
  .ticks {{ display: flex; gap: 2px; margin-top: 8px; }}
  .tick {{ flex: 1; height: 12px; border: 0; border-radius: 3px; opacity: .35; cursor: pointer; padding: 0; }}
  .tick.on {{ opacity: 1; transform: scaleY(1.5); }}
  .tick.day-start {{ margin-left: 8px; }}
  .info {{ display: grid; grid-template-columns: max-content 1fr; gap: 6px 18px; font-size: 14px; margin-bottom: 14px; }}
  .info .k {{ color: {MUTED}; }}
  .info .v {{ font-weight: 800; }}
  .chip {{ color: #fff; border-radius: 9px; padding: 1px 9px; font-size: 13px; }}
  .opts {{ display: flex; gap: 16px; color: {MUTED}; font-size: 13px; margin-top: 10px; }}
  .legend {{ color: {MUTED}; font-size: 12px; margin-top: 10px; max-width: 460px; line-height: 1.5; }}
  .mood-row {{ transition: opacity .25s; }}
</style></head><body>
<h1>🏠 gridworld · {escape(spec.name)}</h1>
<p class="sub">{spec.grid.width}×{spec.grid.height} cells of {spec.grid.cell_m:g} m · moods drawn independently at every
visit: {escape(mood_text)} · {len(days)} day(s), {len(frames)} visits</p>
<div class="layout">
  <div class="card">
    <div id="stage">{frame_divs}</div>
    <div class="controls">
      <button class="ctl" id="prev" title="previous (←)">‹</button>
      <button class="ctl" id="play" title="play / pause (space)">▶</button>
      <button class="ctl" id="next" title="next (→)">›</button>
      <input type="range" id="scrub" min="0" max="{len(frames) - 1}" value="0">
    </div>
    <div class="ticks">{ticks}</div>
    <div class="opts">
      <label><input type="checkbox" id="moves" checked> show moves since last visit</label>
      <label><input type="checkbox" id="anim" checked> animate robot</label>
      <label>speed <select id="speed"><option value="2600">slow</option><option value="1700" selected>normal</option>
        <option value="900">fast</option></select></label>
    </div>
    <div class="legend">Drag the slider or click a tick (colored by mood; gaps separate days). The teal line is the
    robot's path from the white dot to 🤖; hatched cells went unseen, and faded objects in them are ground truth the
    robot missed. Dashed arrows run from where each object was at the previous visit.</div>
  </div>
  <div class="side">
    <div class="card info-card">
      <div class="info">
        <span class="k">day</span><span class="v" id="i-day"></span>
        <span class="k">time</span><span class="v" id="i-time"></span>
        <span class="k">visit</span><span class="v" id="i-visit"></span>
        <span class="k">mood</span><span class="v" id="i-mood"></span>
        <span class="k">cells seen</span><span class="v" id="i-seen"></span>
        <span class="k">objects seen</span><span class="v" id="i-obs"></span>
      </div>
    </div>
    <div class="card">{mood_table_svg(spec, cell=4)}</div>
  </div>
</div>
<script>
const frames = {frames_json};
const nMovable = {len(spec.objects)};
const els = [...document.querySelectorAll('.frame')];
const ticks = [...document.querySelectorAll('.tick')];
const scrub = document.getElementById('scrub');
const playBtn = document.getElementById('play');
let current = -1, timer = null;

function show(i) {{
  i = Math.max(0, Math.min(frames.length - 1, i));
  if (i === current) return;
  if (current >= 0) {{ els[current].classList.remove('on'); ticks[current].classList.remove('on'); }}
  current = i;
  const el = els[i];
  void el.offsetWidth;  // Restart the arrival animation.
  el.classList.add('on'); ticks[i].classList.add('on');
  scrub.value = i;
  const f = frames[i];
  document.getElementById('i-day').textContent = f.day;
  document.getElementById('i-time').textContent = f.time;
  document.getElementById('i-visit').textContent = i === 0 ? '0 (init)' : i;
  document.getElementById('i-mood').innerHTML = f.mood === null ? '–'
    : `<span class="chip" style="background:${{f.color}}">Mood ${{f.mood}}</span>`;
  document.getElementById('i-seen').textContent = f.seen === null ? '–' : `${{f.seen}} in ${{f.steps}} steps`;
  document.getElementById('i-obs').textContent = `${{f.observed}} of ${{nMovable}}`;
  document.querySelectorAll('.mood-row').forEach(r => r.setAttribute('opacity', r.dataset.mood === f.mood ? 0.12 : 0));
}}
function interval() {{ return +document.getElementById('speed').value; }}
function setDraw() {{ document.body.style.setProperty('--draw', (interval() * 0.7 / 1000) + 's'); }}
function play() {{
  if (timer) {{ clearInterval(timer); timer = null; playBtn.textContent = '▶'; return; }}
  if (current === frames.length - 1) show(0);
  playBtn.textContent = '⏸';
  timer = setInterval(() => {{ if (current === frames.length - 1) play(); else show(current + 1); }}, interval());
}}
scrub.addEventListener('input', () => show(+scrub.value));
ticks.forEach(t => t.addEventListener('click', () => show(+t.dataset.i)));
document.getElementById('prev').onclick = () => show(current - 1);
document.getElementById('next').onclick = () => show(current + 1);
playBtn.onclick = play;
document.getElementById('moves').onchange = e => document.body.classList.toggle('no-moves', !e.target.checked);
document.getElementById('anim').onchange = e => document.body.classList.toggle('no-anim', !e.target.checked);
document.getElementById('speed').onchange = () => {{ setDraw(); if (timer) {{ play(); play(); }} }};
document.addEventListener('keydown', e => {{
  if (e.key === 'ArrowRight') show(current + 1);
  else if (e.key === 'ArrowLeft') show(current - 1);
  else if (e.key === ' ') {{ e.preventDefault(); play(); }}
}});
setDraw();
show(parseInt(location.hash.slice(1)) || 0);  // e.g. gridworld.html#5 opens visit 5.
window.addEventListener('hashchange', () => show(parseInt(location.hash.slice(1)) || 0));
</script>
</body></html>
"""
