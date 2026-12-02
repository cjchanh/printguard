"""Zero-dependency visualisation for PrintGuard.

Three artefacts are produced here, all from the standard library only:

* :func:`render_heatmap_png` - a top-down bed heatmap of printed height with
  risk markers, written as an RGBA PNG by hand (``zlib`` + ``struct``).
* :func:`render_delta_png` - a green/red height-and-risk delta between two
  simulations, pixel-aligned with the heatmap.
* :func:`render_html_inspector` - a standalone HTML5 + Canvas inspector with an
  animated nozzle mascot ("Nozzy") driven by ``SimulationResult.animation_trace``.

No third-party package is imported, no network resource is referenced, and no
machine-specific path or address is embedded.  Every user-supplied string that
reaches the HTML is escaped, and the embedded JSON payload escapes ``<`` so a
crafted file name cannot close the script element.
"""

from __future__ import annotations

import html as _html
import json
import math
import re
import struct
import zlib
from pathlib import Path

from .simulator import SimulationResult, simulate

__all__ = [
    "render_heatmap_png",
    "render_delta_png",
    "render_html_inspector",
    "run_demo_gallery",
]

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------

_BED_BG = (15, 23, 42)        # #0f172a dark slate bed
_OUTER_BG = (6, 10, 18)       # page surround
_GRID_MINOR = (51, 65, 85)
_GRID_MAJOR = (71, 85, 105)
_BED_BORDER = (51, 65, 85)
_PANEL_BG = (10, 16, 28)
_TEXT = (226, 232, 240)
_TEXT_DIM = (100, 116, 139)
_TEXT_MID = (148, 163, 184)

_RED = (248, 60, 60)
_MAGENTA = (232, 64, 196)
_AMBER = (251, 191, 36)
_GREEN = (34, 197, 94)

_VERDICT_COLOR = {
    "PASS": (52, 211, 153),
    "WARN": (251, 191, 36),
    "FAIL": (244, 63, 94),
}

#: Viridis body warming into amber at the hot end.
_RAMP = (
    (0.00, (68, 1, 84)),
    (0.22, (59, 82, 139)),
    (0.45, (33, 145, 140)),
    (0.68, (94, 201, 98)),
    (0.85, (233, 213, 60)),
    (1.00, (255, 146, 43)),
)

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _field(obj, name, default=None):
    """Read ``name`` from a dataclass-like object or a plain mapping."""

    if isinstance(obj, dict):
        value = obj.get(name, None)
    else:
        value = getattr(obj, name, None)
    return default if value is None else value


def _finite(value, default=0.0):
    """Coerce ``value`` to a finite float, falling back to ``default``."""

    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(number):
        return float(default)
    return number


def _clamp(value, low, high):
    return low if value < low else high if value > high else value


def _mix(a, b, t):
    t = _clamp(t, 0.0, 1.0)
    return (
        int(round(a[0] + (b[0] - a[0]) * t)),
        int(round(a[1] + (b[1] - a[1]) * t)),
        int(round(a[2] + (b[2] - a[2]) * t)),
    )


def _ramp(t):
    """Sample the height ramp, returning an ``(r, g, b)`` tuple."""

    t = _clamp(t, 0.0, 1.0)
    for index in range(len(_RAMP) - 1):
        lo_pos, lo_col = _RAMP[index]
        hi_pos, hi_col = _RAMP[index + 1]
        if t <= hi_pos:
            span = hi_pos - lo_pos
            return _mix(lo_col, hi_col, 0.0 if span <= 0 else (t - lo_pos) / span)
    return _RAMP[-1][1]


def _grid_of(sim):
    """Return ``(grid, max_value)`` for a simulation's printed-height map."""

    grid = _field(sim, "heightmap_grid", []) or []
    if not isinstance(grid, list) or not grid:
        return [], 0.0
    peak = 0.0
    for row in grid:
        if not isinstance(row, (list, tuple)):
            continue
        for value in row:
            number = _finite(value, 0.0)
            if number > peak:
                peak = number
    return grid, peak


def _sample_grid(grid, fx, fy):
    """Nearest-neighbour sample of a ``[row][col]`` grid at fractional coords."""

    rows = len(grid)
    if rows == 0:
        return 0.0
    cols = len(grid[0]) if isinstance(grid[0], (list, tuple)) else 0
    if cols == 0:
        return 0.0
    col = int(_clamp(fx, 0.0, 0.999999) * cols)
    row = int(_clamp(fy, 0.0, 0.999999) * rows)
    try:
        return _finite(grid[row][col], 0.0)
    except (IndexError, TypeError):
        return 0.0


def _risk_kind(code, severity):
    """Classify a risk point for marker drawing."""

    code = str(code or "").upper()
    severity = str(severity or "").upper()
    if code.startswith("COLLISION") or code == "OUT_OF_BOUNDS":
        return "fail"
    if code == "FLOATING_EXTRUSION":
        return "float"
    if severity == "WARN" or code == "TIGHT_CLEARANCE":
        return "warn"
    return ""


# ---------------------------------------------------------------------------
# PNG primitives
# ---------------------------------------------------------------------------


class _Canvas:
    """A tiny RGBA framebuffer drawn to through alpha-blended primitives."""

    __slots__ = ("w", "h", "px")

    def __init__(self, width, height, fill=(0, 0, 0, 255)):
        self.w = int(width)
        self.h = int(height)
        color = bytes(
            (
                int(fill[0]) & 0xFF,
                int(fill[1]) & 0xFF,
                int(fill[2]) & 0xFF,
                255 if len(fill) < 4 else int(fill[3]) & 0xFF,
            )
        )
        self.px = [bytearray(color * self.w) for _ in range(self.h)]

    # -- pixels ---------------------------------------------------------
    def blend(self, x, y, color, alpha=255):
        if x < 0 or y < 0 or x >= self.w or y >= self.h:
            return
        alpha = int(alpha)
        if alpha <= 0:
            return
        row = self.px[y]
        i = x * 4
        r, g, b = int(color[0]), int(color[1]), int(color[2])
        if alpha >= 255:
            row[i] = r
            row[i + 1] = g
            row[i + 2] = b
            row[i + 3] = 255
            return
        inv = 255 - alpha
        row[i] = (r * alpha + row[i] * inv) // 255
        row[i + 1] = (g * alpha + row[i + 1] * inv) // 255
        row[i + 2] = (b * alpha + row[i + 2] * inv) // 255
        row[i + 3] = 255

    # -- shapes ---------------------------------------------------------
    def fill_rect(self, x0, y0, x1, y1, color, alpha=255):
        x0 = int(math.floor(x0))
        y0 = int(math.floor(y0))
        x1 = int(math.ceil(x1))
        y1 = int(math.ceil(y1))
        x0 = max(0, min(self.w, x0))
        x1 = max(0, min(self.w, x1))
        y0 = max(0, min(self.h, y0))
        y1 = max(0, min(self.h, y1))
        if x1 <= x0 or y1 <= y0:
            return
        alpha = int(alpha)
        if alpha >= 255:
            chunk = bytes(
                (int(color[0]), int(color[1]), int(color[2]), 255)
            ) * (x1 - x0)
            for y in range(y0, y1):
                self.px[y][x0 * 4 : x1 * 4] = chunk
            return
        for y in range(y0, y1):
            for x in range(x0, x1):
                self.blend(x, y, color, alpha)

    def circle(self, cx, cy, radius, color, alpha=255):
        """Anti-aliased filled disc."""

        if radius <= 0:
            return
        rr = float(radius)
        x0 = max(0, int(math.floor(cx - rr - 1)))
        x1 = min(self.w, int(math.ceil(cx + rr + 1)))
        y0 = max(0, int(math.floor(cy - rr - 1)))
        y1 = min(self.h, int(math.ceil(cy + rr + 1)))
        alpha = int(alpha)
        limit = (rr + 0.5) ** 2
        for y in range(y0, y1):
            dy = y + 0.5 - cy
            for x in range(x0, x1):
                dx = x + 0.5 - cx
                dist_sq = dx * dx + dy * dy
                if dist_sq > limit:
                    continue
                cover = rr - math.sqrt(dist_sq) + 0.5
                self.blend(x, y, color, alpha if cover >= 1.0 else int(alpha * cover))

    def ring(self, cx, cy, radius, color, alpha=255, thickness=2.0):
        if radius <= 0:
            return
        half = max(0.5, float(thickness) / 2.0)
        x0 = max(0, int(math.floor(cx - radius - half - 1)))
        x1 = min(self.w, int(math.ceil(cx + radius + half + 1)))
        y0 = max(0, int(math.floor(cy - radius - half - 1)))
        y1 = min(self.h, int(math.ceil(cy + radius + half + 1)))
        alpha = int(alpha)
        for y in range(y0, y1):
            dy = y + 0.5 - cy
            for x in range(x0, x1):
                dx = x + 0.5 - cx
                dist = math.hypot(dx, dy)
                cover = half - abs(dist - radius) + 0.5
                if cover <= 0:
                    continue
                self.blend(x, y, color, alpha if cover >= 1.0 else int(alpha * cover))

    def line(self, x0, y0, x1, y1, color, alpha=255, thickness=1.5):
        steps = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
        steps = max(1, min(steps, 4096))
        radius = max(0.5, float(thickness) / 2.0)
        for step in range(steps + 1):
            t = step / steps
            self.circle(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, radius, color, alpha)


def _png_bytes(canvas):
    """Encode the framebuffer as an 8-bit RGBA PNG."""

    raw = bytearray()
    for row in canvas.px:
        raw.append(0)  # filter type 0 (None)
        raw += row
    compressed = zlib.compress(bytes(raw), 9)

    def chunk(tag, payload):
        return (
            struct.pack(">I", len(payload))
            + tag
            + payload
            + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
        )

    header = struct.pack(">IIBBBBB", canvas.w, canvas.h, 8, 6, 0, 0, 0)
    return (
        _PNG_SIGNATURE
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", compressed)
        + chunk(b"IEND", b"")
    )


def _write_png(output_path, canvas):
    path = Path(output_path)
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_png_bytes(canvas))
    return path


# ---------------------------------------------------------------------------
# 5x7 bitmap font (legend and header labels only)
# ---------------------------------------------------------------------------

_FONT_SRC = """
_ 00000 00000 00000 00000 00000 00000 00000
A 01110 10001 10001 11111 10001 10001 10001
B 11110 10001 10001 11110 10001 10001 11110
C 01110 10001 10000 10000 10000 10001 01110
D 11110 10001 10001 10001 10001 10001 11110
E 11111 10000 10000 11110 10000 10000 11111
F 11111 10000 10000 11110 10000 10000 10000
G 01110 10001 10000 10111 10001 10001 01111
H 10001 10001 10001 11111 10001 10001 10001
I 01110 00100 00100 00100 00100 00100 01110
J 00111 00010 00010 00010 00010 10010 01100
K 10001 10010 10100 11000 10100 10010 10001
L 10000 10000 10000 10000 10000 10000 11111
M 10001 11011 10101 10101 10001 10001 10001
N 10001 11001 10101 10011 10001 10001 10001
O 01110 10001 10001 10001 10001 10001 01110
P 11110 10001 10001 11110 10000 10000 10000
Q 01110 10001 10001 10001 10101 10010 01101
R 11110 10001 10001 11110 10100 10010 10001
S 01111 10000 10000 01110 00001 00001 11110
T 11111 00100 00100 00100 00100 00100 00100
U 10001 10001 10001 10001 10001 10001 01110
V 10001 10001 10001 10001 10001 01010 00100
W 10001 10001 10001 10101 10101 11011 10001
X 10001 10001 01010 00100 01010 10001 10001
Y 10001 10001 01010 00100 00100 00100 00100
Z 11111 00001 00010 00100 01000 10000 11111
0 01110 10001 10011 10101 11001 10001 01110
1 00100 01100 00100 00100 00100 00100 01110
2 01110 10001 00001 00010 00100 01000 11111
3 11111 00010 00100 00010 00001 10001 01110
4 00010 00110 01010 10010 11111 00010 00010
5 11111 10000 11110 00001 00001 10001 01110
6 00110 01000 10000 11110 10001 10001 01110
7 11111 00001 00010 00100 01000 01000 01000
8 01110 10001 10001 01110 10001 10001 01110
9 01110 10001 10001 01111 00001 00010 01100
. 00000 00000 00000 00000 00000 01100 01100
, 00000 00000 00000 00000 01100 01100 11000
- 00000 00000 00000 11111 00000 00000 00000
+ 00000 00100 00100 11111 00100 00100 00000
% 11001 11010 00010 00100 01000 01011 10011
/ 00001 00010 00010 00100 01000 01000 10000
: 00000 01100 01100 00000 01100 01100 00000
! 00100 00100 00100 00100 00100 00000 00100
? 01110 10001 00001 00010 00100 00000 00100
( 00010 00100 01000 01000 01000 00100 00010
) 01000 00100 00010 00010 00010 00100 01000
> 10000 01000 00100 00010 00100 01000 10000
< 00001 00010 00100 01000 00100 00010 00001
"""

_FONT = {}
for _line in _FONT_SRC.strip().splitlines():
    _parts = _line.split()
    if len(_parts) >= 8:
        _FONT[_parts[0]] = tuple(_parts[1:8])
_FONT[" "] = _FONT.pop("_", ("00000",) * 7)
del _line, _parts


def _text_width(text, scale):
    return max(0, len(text) * 6 * scale - scale)


def _text(canvas, x, y, text, color, scale=2, alpha=255, max_chars=None):
    """Draw a 5x7 uppercase label.  Unknown glyphs render as ``?``."""

    if max_chars is not None and len(text) > max_chars:
        text = text[: max(0, max_chars - 1)] + "."
    cursor = int(x)
    for char in str(text).upper():
        if char == "_":  # profile ids read better with a space
            char = " "
        glyph = _FONT.get(char, _FONT["?"])
        for row_index, row in enumerate(glyph):
            top = int(y) + row_index * scale
            for col_index, bit in enumerate(row):
                if bit == "1":
                    canvas.fill_rect(
                        cursor + col_index * scale,
                        top,
                        cursor + (col_index + 1) * scale,
                        top + scale,
                        color,
                        alpha,
                    )
        cursor += 6 * scale


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


class _Layout:
    __slots__ = ("x", "y", "w", "h", "scale", "legend_h")

    def __init__(self, x, y, w, h, scale, legend_h):
        self.x = x
        self.y = y
        self.w = w
        self.h = h
        self.scale = scale
        self.legend_h = legend_h


def _layout(width, height, bed_x, bed_y):
    header_h = 44.0
    legend_h = 62.0
    pad = 22.0
    avail_w = max(16.0, width - 2 * pad)
    avail_h = max(16.0, height - header_h - legend_h - 10.0)
    scale = min(avail_w / bed_x, avail_h / bed_y)
    bed_w = bed_x * scale
    bed_h = bed_y * scale
    x = (width - bed_w) / 2.0
    y = header_h + (avail_h - bed_h) / 2.0
    return _Layout(x, y, bed_w, bed_h, scale, legend_h)


def _paint_bed(canvas, lay, bed_x, bed_y):
    canvas.fill_rect(lay.x, lay.y, lay.x + lay.w, lay.y + lay.h, _BED_BG)

    step_mm = 10.0 if max(bed_x, bed_y) <= 320 else 20.0
    x_mm = step_mm
    while x_mm < bed_x - 1e-6:
        px = lay.x + x_mm * lay.scale
        major = abs((x_mm % 50.0)) < 1e-6
        canvas.fill_rect(
            px, lay.y, px + 1, lay.y + lay.h,
            _GRID_MAJOR if major else _GRID_MINOR,
            120 if major else 62,
        )
        x_mm += step_mm
    y_mm = step_mm
    while y_mm < bed_y - 1e-6:
        py = lay.y + lay.h - y_mm * lay.scale
        major = abs((y_mm % 50.0)) < 1e-6
        canvas.fill_rect(
            lay.x, py, lay.x + lay.w, py + 1,
            _GRID_MAJOR if major else _GRID_MINOR,
            120 if major else 62,
        )
        y_mm += step_mm

    canvas.fill_rect(lay.x, lay.y, lay.x + lay.w, lay.y + 1, _BED_BORDER)
    canvas.fill_rect(lay.x, lay.y + lay.h - 1, lay.x + lay.w, lay.y + lay.h, _BED_BORDER)
    canvas.fill_rect(lay.x, lay.y, lay.x + 1, lay.y + lay.h, _BED_BORDER)
    canvas.fill_rect(lay.x + lay.w - 1, lay.y, lay.x + lay.w, lay.y + lay.h, _BED_BORDER)


def _paint_heat(canvas, lay, grid, peak):
    if not grid or peak <= 0:
        return
    rows = len(grid)
    cols = len(grid[0]) if isinstance(grid[0], (list, tuple)) else 0
    if rows == 0 or cols == 0:
        return
    cell_w = lay.w / cols
    cell_h = lay.h / rows
    for row in range(rows):
        source = grid[row]
        if not isinstance(source, (list, tuple)):
            continue
        top = lay.y + lay.h - (row + 1) * cell_h
        for col in range(cols):
            try:
                value = _finite(source[col], 0.0)
            except IndexError:  # ragged grid from a foreign producer
                continue
            if value <= 0.02:
                continue
            t = (value / peak) ** 0.62
            color = _ramp(t)
            canvas.fill_rect(
                lay.x + col * cell_w,
                top,
                lay.x + (col + 1) * cell_w + 1,
                top + cell_h + 1,
                color,
                236,
            )


def _paint_markers(canvas, lay, points):
    seen = set()
    drawn = 0
    unit = max(1.0, canvas.w / 768.0)
    for item in points or []:
        if drawn >= 1500:
            break
        code = _field(item, "code", "")
        severity = _field(item, "severity", "")
        kind = _risk_kind(code, severity)
        if not kind:
            continue
        x_mm = _finite(_field(item, "x", _field(item, "x_mm", 0.0)), 0.0)
        y_mm = _finite(_field(item, "y", _field(item, "y_mm", 0.0)), 0.0)
        px = lay.x + x_mm * lay.scale
        py = lay.y + lay.h - y_mm * lay.scale
        # Out-of-bounds hits fall outside the bed; pin them to the border so
        # the operator still sees where the head tried to go.
        px = _clamp(px, lay.x + 8.0, lay.x + lay.w - 8.0)
        py = _clamp(py, lay.y + 8.0, lay.y + lay.h - 8.0)
        key = (int(px // 9), int(py // 9), kind)
        if key in seen:
            continue
        seen.add(key)
        drawn += 1
        if kind == "fail":
            canvas.circle(px, py, 8.0 * unit, _RED, 46)
            canvas.ring(px, py, 8.0 * unit, _RED, 235, 2.2 * unit)
            canvas.line(
                px - 5 * unit, py - 5 * unit,
                px + 5 * unit, py + 5 * unit,
                _RED, 245, 2.4 * unit,
            )
            canvas.line(
                px + 5 * unit, py - 5 * unit,
                px - 5 * unit, py + 5 * unit,
                _RED, 245, 2.4 * unit,
            )
        elif kind == "float":
            canvas.circle(px, py, 7.5 * unit, _MAGENTA, 52)
            canvas.ring(px, py, 7.5 * unit, _MAGENTA, 235, 2.2 * unit)
            canvas.line(
                px, py - 5 * unit, px, py + 5 * unit, _MAGENTA, 240, 2.2 * unit
            )
            canvas.line(
                px - 5 * unit, py, px + 5 * unit, py, _MAGENTA, 240, 2.2 * unit
            )
        else:
            canvas.circle(px, py, 7.0 * unit, _AMBER, 40)
            canvas.ring(px, py, 7.0 * unit, _AMBER, 220, 2.0 * unit)


def _paint_header(
    canvas, width, verdict, profile_id, source_name, extra="", kind="HEATMAP"
):
    color = _VERDICT_COLOR.get(str(verdict).upper(), _TEXT_MID)
    _text(canvas, 24, 12, "PRINTGUARD", _TEXT, 2)
    _text(
        canvas,
        24 + _text_width("PRINTGUARD", 2) + 10,
        12,
        kind,
        _TEXT_DIM,
        2,
    )
    right = "%s  %s" % (str(verdict).upper(), str(profile_id))
    if extra:
        right = "%s  %s" % (right, extra)
    right_x = max(24, width - 24 - _text_width(right, 2))
    _text(canvas, right_x, 12, right, color, 2)
    max_chars = max(8, int((width - 48) / 12))
    _text(canvas, 24, 28, str(source_name) or "(unnamed)", _TEXT_DIM, 2, max_chars=max_chars)


def _paint_legend(canvas, width, height, entries):
    top = height - 62
    canvas.fill_rect(0, top, width, height, _PANEL_BG)
    canvas.fill_rect(0, top, width, top + 1, (30, 41, 59))
    slot = width / float(len(entries))
    swatch = 22
    for index, (color, label, kind) in enumerate(entries):
        sx = slot * index + 20
        sy = top + 18
        if kind == "x":
            canvas.fill_rect(sx, sy, sx + swatch, sy + swatch, (30, 41, 59))
            canvas.ring(sx + swatch / 2, sy + swatch / 2, 7.5, color, 240, 2.0)
            canvas.line(
                sx + 4, sy + 4, sx + swatch - 4, sy + swatch - 4, color, 240, 2.0
            )
            canvas.line(
                sx + swatch - 4, sy + 4, sx + 4, sy + swatch - 4, color, 240, 2.0
            )
        else:
            canvas.fill_rect(sx, sy, sx + swatch, sy + swatch, color, 255)
            canvas.fill_rect(sx, sy, sx + swatch, sy + 1, (255, 255, 255), 28)
        _text(canvas, sx + swatch + 10, sy + 7, str(label), _TEXT_MID, 2)


def _heat_legend_entries(peak):
    return (
        (_ramp(0.05), "LOW", "swatch"),
        (_ramp(0.35), "MID", "swatch"),
        (_ramp(0.68), "HIGH", "swatch"),
        (_ramp(0.97), "PEAK", "swatch"),
        (_RED, "RISK", "x"),
    )


# ---------------------------------------------------------------------------
# PNG renderers
# ---------------------------------------------------------------------------


def render_heatmap_png(sim: SimulationResult, output_path, *, width=768, height=768):
    """Render a top-down printed-height heatmap with risk markers.

    Parameters
    ----------
    sim:
        A :class:`~printguard.simulator.SimulationResult`.
    output_path:
        Destination ``.png`` path; parent folders are created on demand.
    width, height:
        Canvas size in pixels (default 768 x 768).

    Returns
    -------
    Path
        The written file.
    """

    width = max(96, int(width))
    height = max(96, int(height))
    bed_x = _finite(_field(sim, "bed_x_mm", 256.0), 256.0) or 256.0
    bed_y = _finite(_field(sim, "bed_y_mm", bed_x), bed_x) or bed_x
    grid, peak = _grid_of(sim)

    canvas = _Canvas(width, height, _OUTER_BG)
    lay = _layout(width, height, bed_x, bed_y)
    _paint_bed(canvas, lay, bed_x, bed_y)
    _paint_heat(canvas, lay, grid, peak)
    _paint_markers(canvas, lay, _field(sim, "risk_points", []) or [])
    extra = ("MAX %.1f MM" % peak) if peak > 0 else ""
    _paint_header(
        canvas,
        width,
        _field(sim, "verdict", "PASS"),
        _field(sim, "profile_id", ""),
        _field(sim, "source_name", ""),
        extra,
    )
    _paint_legend(canvas, width, height, _heat_legend_entries(peak))
    return _write_png(output_path, canvas)


def render_delta_png(
    sim_a: SimulationResult,
    sim_b: SimulationResult,
    output_path,
    *,
    width=768,
    height=768,
):
    """Render a green/red delta map between two simulations.

    Green cells are where simulation B removed printed height or risk; red
    cells are where B added height or risk.  Cell size and canvas default match
    :func:`render_heatmap_png`, so the two images align one-to-one.
    """

    width = max(96, int(width))
    height = max(96, int(height))
    bed_x = _finite(_field(sim_b, "bed_x_mm", _field(sim_a, "bed_x_mm", 256.0)), 256.0)
    bed_y = _finite(_field(sim_b, "bed_y_mm", _field(sim_a, "bed_y_mm", bed_x)), bed_x)
    bed_x = bed_x or 256.0
    bed_y = bed_y or bed_x

    grid_a, _peak_a = _grid_of(sim_a)
    grid_b, _peak_b = _grid_of(sim_b)

    canvas = _Canvas(width, height, _OUTER_BG)
    lay = _layout(width, height, bed_x, bed_y)
    _paint_bed(canvas, lay, bed_x, bed_y)

    risk_a = _risk_cells(_field(sim_a, "risk_points", []) or [])
    risk_b = _risk_cells(_field(sim_b, "risk_points", []) or [])

    rows = len(grid_b) or len(grid_a) or 1
    cols = (len(grid_b[0]) if grid_b else (len(grid_a[0]) if grid_a else 1)) or 1
    cell_w = lay.w / cols
    cell_h = lay.h / rows
    added = 0
    removed = 0

    for row in range(rows):
        top = lay.y + lay.h - (row + 1) * cell_h
        fy = (row + 0.5) / rows
        for col in range(cols):
            fx = (col + 0.5) / cols
            height_a = _sample_grid(grid_a, fx, fy)
            height_b = _sample_grid(grid_b, fx, fy)
            delta = height_b - height_a
            x_mm = fx * bed_x
            y_mm = fy * bed_y
            key = (int(x_mm / 2.0), int(y_mm / 2.0))
            risk_delta = (1 if key in risk_b else 0) - (1 if key in risk_a else 0)

            if delta < -0.02 or risk_delta < 0:
                strength = min(1.0, abs(delta) / 1.5 + (0.55 if risk_delta < 0 else 0.0))
                color = _mix((15, 23, 42), _GREEN, 0.35 + 0.65 * strength)
                alpha = 120 + int(135 * strength)
                removed += 1
            elif delta > 0.02 or risk_delta > 0:
                strength = min(1.0, delta / 1.5 + (0.55 if risk_delta > 0 else 0.0))
                color = _mix((15, 23, 42), (239, 68, 68), 0.35 + 0.65 * strength)
                alpha = 120 + int(135 * strength)
                added += 1
            else:
                continue
            canvas.fill_rect(
                lay.x + col * cell_w,
                top,
                lay.x + (col + 1) * cell_w + 1,
                top + cell_h + 1,
                color,
                alpha,
            )

    extra = "+%d -%d CELLS" % (added, removed)
    _paint_header(
        canvas,
        width,
        _field(sim_b, "verdict", "PASS"),
        _field(sim_b, "profile_id", ""),
        "%s  ->  %s"
        % (
            _field(sim_a, "source_name", "A") or "A",
            _field(sim_b, "source_name", "B") or "B",
        ),
        extra,
        kind="DELTA",
    )
    entries = (
        (_GREEN, "REMOVED", "swatch"),
        ((134, 239, 172), "LESS", "swatch"),
        ((51, 65, 85), "SAME", "swatch"),
        ((252, 165, 165), "MORE", "swatch"),
        ((239, 68, 68), "ADDED", "swatch"),
    )
    _paint_legend(canvas, width, height, entries)
    return _write_png(output_path, canvas)


def _risk_cells(points):
    cells = set()
    for item in points:
        x_mm = _finite(_field(item, "x", _field(item, "x_mm", 0.0)), 0.0)
        y_mm = _finite(_field(item, "y", _field(item, "y_mm", 0.0)), 0.0)
        cells.add((int(x_mm / 2.0), int(y_mm / 2.0)))
    return cells


# ---------------------------------------------------------------------------
# Demo gallery
# ---------------------------------------------------------------------------

_DEMO_CENTER = 128.0
_DEMO_AREA = math.pi * (1.75 / 2.0) ** 2


def _demo_writer(lines):
    """Return ``(travel, extrude)`` closures that append to ``lines``."""

    state = {"x": 0.0, "y": 0.0, "e": 0.0}

    def travel(tx, ty, feed=6000):
        lines.append("G1 X%.3f Y%.3f F%d" % (tx, ty, feed))
        state["x"], state["y"] = float(tx), float(ty)

    def extrude(tx, ty, feed=1200.0):
        distance = math.hypot(tx - state["x"], ty - state["y"])
        state["e"] += distance * 0.45 * 0.2 / _DEMO_AREA
        lines.append(
            "G1 X%.3f Y%.3f E%.5f F%.0f"
            % (tx, ty, state["e"], feed)
        )
        state["x"], state["y"] = float(tx), float(ty)

    return travel, extrude


def _demo_square(travel, extrude, center_x, center_y, size):
    half = size / 2.0
    travel(center_x - half, center_y - half)
    extrude(center_x + half, center_y - half)
    extrude(center_x + half, center_y + half)
    extrude(center_x - half, center_y + half)
    extrude(center_x - half, center_y - half)


def _demo_clean_gcode(layers=14, size=72.0):
    lines = ["; printguard demo: clean tower", "M82", "G90", "G28", "G92 E0", "M104 S210"]
    travel, extrude = _demo_writer(lines)
    for index in range(layers):
        lines.append("G1 Z%.3f F600" % (0.2 * (index + 1)))
        lines.append("; TYPE:Outer wall")
        _demo_square(travel, extrude, _DEMO_CENTER, _DEMO_CENTER, size)
        lines.append("; TYPE:Internal infill")
        extrude(_DEMO_CENTER + size / 2.0, _DEMO_CENTER)
    return "\n".join(lines) + "\n"


def _demo_collision_gcode(layers=100, size=52.0):
    lines = ["; printguard demo: tall tower plus low traverse", "M82", "G90", "G28", "G92 E0"]
    travel, extrude = _demo_writer(lines)
    for index in range(layers):
        lines.append("G1 Z%.3f F600" % (0.2 * (index + 1)))
        lines.append("; TYPE:Outer wall")
        _demo_square(travel, extrude, _DEMO_CENTER, _DEMO_CENTER, size)
    lines.append("G1 Z0.200 F600")
    lines.append("; TYPE:Internal infill")
    travel(_DEMO_CENTER - 40.0, _DEMO_CENTER, feed=6000)
    extrude(_DEMO_CENTER + 40.0, _DEMO_CENTER)
    return "\n".join(lines) + "\n"


def _demo_out_of_bounds_gcode(size=70.0):
    lines = ["; printguard demo: out of bounds travel", "M82", "G90", "G28", "G92 E0", "M104 S210"]
    travel, extrude = _demo_writer(lines)
    lines.append("G1 Z0.200 F600")
    lines.append("; TYPE:Internal infill")
    _demo_square(travel, extrude, _DEMO_CENTER, _DEMO_CENTER, size)
    travel(999.0, _DEMO_CENTER)
    return "\n".join(lines) + "\n"


def run_demo_gallery(output_dir, *, width=900, height=760):
    """Simulate three demo jobs and write a heatmap plus tracker for each.

    Returns a small summary dict.  This is what ``printguard demo`` wraps.
    """

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    scenarios = (
        ("clean_tower", _demo_clean_gcode()),
        ("tall_tower_low_traverse", _demo_collision_gcode()),
        ("out_of_bounds", _demo_out_of_bounds_gcode()),
    )

    summaries = []
    results = {}
    for name, gcode in scenarios:
        sim = simulate(gcode, profile="generic_corexy_256")
        sim.source_name = "demo_%s.gcode" % name
        results[name] = sim
        png_path = render_heatmap_png(
            sim, out / ("%s_heatmap.png" % name), width=width, height=height
        )
        html_path = render_html_inspector(
            sim, out / ("%s.html" % name), title="PrintGuard demo: %s" % name
        )
        summaries.append(
            {
                "name": name,
                "verdict": sim.verdict,
                "findings": len(sim.findings),
                "heatmap": str(png_path),
                "tracker": str(html_path),
            }
        )

    clean = results.get("clean_tower")
    worst = results.get("out_of_bounds") or results.get("tall_tower_low_traverse")
    if clean is not None and worst is not None:
        render_delta_png(
            clean, worst, out / "clean_to_risk_delta.png", width=width, height=height
        )

    return {"output_dir": str(out), "scenarios": summaries}


# ---------------------------------------------------------------------------
# HTML inspector payload
# ---------------------------------------------------------------------------

_MAX_FINDINGS = 400


def _json_for_script(payload):
    """Serialise ``payload`` so it can never terminate the script element."""

    text = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        default=str,
    )
    return (
        text.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _coarse_grid(grid, limit=72):
    if not grid:
        return [], 0.0
    rows = len(grid)
    cols = len(grid[0]) if isinstance(grid[0], (list, tuple)) else 0
    if rows == 0 or cols == 0:
        return [], 0.0
    step_y = max(1, int(math.ceil(rows / float(limit))))
    step_x = max(1, int(math.ceil(cols / float(limit))))
    coarse = []
    peak = 0.0
    for row in range(0, rows, step_y):
        out_row = []
        for col in range(0, cols, step_x):
            best = 0.0
            for sub_row in range(row, min(rows, row + step_y)):
                line = grid[sub_row]
                if not isinstance(line, (list, tuple)):
                    continue
                for sub_col in range(col, min(cols, col + step_x)):
                    try:
                        value = _finite(line[sub_col], 0.0)
                    except IndexError:  # ragged grid from a foreign producer
                        continue
                    if value > best:
                        best = value
            out_row.append(round(best, 2))
            if best > peak:
                peak = best
        coarse.append(out_row)
    return coarse, round(peak, 3)


def _frame_records(sim):
    raw = _field(sim, "animation_trace", []) or []
    frames = []
    for item in raw:
        frame = {
            "l": int(_finite(_field(item, "l", 0), 0)),
            "x0": _finite(_field(item, "x0", 0.0), 0.0),
            "y0": _finite(_field(item, "y0", 0.0), 0.0),
            "z0": _finite(_field(item, "z0", 0.0), 0.0),
            "x1": _finite(_field(item, "x1", 0.0), 0.0),
            "y1": _finite(_field(item, "y1", 0.0), 0.0),
            "z1": _finite(_field(item, "z1", 0.0), 0.0),
            "t": _finite(_field(item, "t", 0.0), 0.0),
            "tr": int(_finite(_field(item, "tr", 0), 0)) % 16,
            "spd": _finite(_field(item, "spd", 0.0), 0.0),
            "flw": _finite(_field(item, "flw", 0.0), 0.0),
            "sev": _field(item, "sev", None),
            "code": _field(item, "code", None),
        }
        frames.append(frame)
    frames.sort(key=lambda frame: (frame["l"], frame["t"]))
    return frames


def _finding_records(sim):
    raw = _field(sim, "findings", []) or []
    records = []
    for item in raw:
        records.append(
            {
                "code": str(_field(item, "code", "") or ""),
                "severity": str(_field(item, "severity", "") or ""),
                "layer": int(_finite(_field(item, "layer", 0), 0)),
                "x": _finite(_field(item, "x_mm", 0.0), 0.0),
                "y": _finite(_field(item, "y_mm", 0.0), 0.0),
                "z": _finite(_field(item, "z_mm", 0.0), 0.0),
                "message": str(_field(item, "message", "") or ""),
                "suggestion": str(_field(item, "suggestion", "") or ""),
            }
        )
    records.sort(key=lambda item: (item["layer"], item["code"]))
    return records[:_MAX_FINDINGS]


def _zones_for(profile_id):
    try:
        from .profiles import get_profile

        profile = get_profile(profile_id)
    except Exception:  # pragma: no cover - unknown profile id
        return []
    zones = []
    for zone in getattr(profile, "zones", ()) or ():
        try:
            zones.append(zone.to_dict())
        except AttributeError:
            zones.append(
                {
                    "name": getattr(zone, "name", "zone"),
                    "z_min_mm": _finite(getattr(zone, "z_min_mm", 0.0)),
                    "z_max_mm": _finite(getattr(zone, "z_max_mm", 0.0)),
                    "dx_neg_mm": _finite(getattr(zone, "dx_neg_mm", 0.0)),
                    "dx_pos_mm": _finite(getattr(zone, "dx_pos_mm", 0.0)),
                    "dy_neg_mm": _finite(getattr(zone, "dy_neg_mm", 0.0)),
                    "dy_pos_mm": _finite(getattr(zone, "dy_pos_mm", 0.0)),
                }
            )
    return zones


def _build_payload(sim, title=None, source_name=None):
    bed_x = _finite(_field(sim, "bed_x_mm", 256.0), 256.0) or 256.0
    bed_y = _finite(_field(sim, "bed_y_mm", bed_x), bed_x) or bed_x
    profile_id = str(_field(sim, "profile_id", "") or "")
    verdict = str(_field(sim, "verdict", "PASS") or "PASS").upper()
    name = source_name if source_name is not None else _field(sim, "source_name", "")
    name = str(name or "")

    frames = _frame_records(sim)
    findings = _finding_records(sim)
    grid, grid_peak = _coarse_grid(_field(sim, "heightmap_grid", []) or [])

    max_z = 0.0
    for frame in frames:
        if frame["z1"] > max_z:
            max_z = frame["z1"]
        if frame["z0"] > max_z:
            max_z = frame["z0"]
    stats = _field(sim, "stats", {}) or {}
    max_z = max(max_z, _finite(_field(stats, "bed_max_z_mm", 0.0), 0.0), 0.0)

    if not frames:
        # Without a trace, park Nozzy on the first finding so the page is alive.
        fallback = findings[0] if findings else None
        x = fallback["x"] if fallback else bed_x / 2.0
        y = fallback["y"] if fallback else bed_y / 2.0
        z = fallback["z"] if fallback else 0.0
        frames = [
            {
                "l": fallback["layer"] if fallback else 0,
                "x0": x, "y0": y, "z0": z,
                "x1": x, "y1": y, "z1": z,
                "t": 0.0, "tr": 0, "spd": 0.0, "flw": 0.0,
                "sev": fallback["severity"] if fallback else None,
                "code": fallback["code"] if fallback else None,
            }
        ]

    meta = {
        "title": str(title or ("PrintGuard Inspector: %s" % (name or "unnamed"))),
        "source": name,
        "verdict": verdict,
        "profile": profile_id,
        "layers": int(_finite(_field(sim, "layer_count", 0), 0)),
        "moves": int(_finite(_field(sim, "move_count", 0), 0)),
        "estimated": _finite(_field(sim, "estimated_time_s", 0.0), 0.0),
        "elapsed": _finite(_field(sim, "elapsed_s", 0.0), 0.0),
        "clearance": _finite(_field(sim, "min_clearance_mm", 0.0), 0.0),
        "maxZ": round(max_z, 3),
        "checkCounts": _field(stats, "check_counts", {}) or {},
    }

    return {
        "meta": meta,
        "bed": {"x": bed_x, "y": bed_y},
        "zones": _zones_for(profile_id),
        "frames": frames,
        "findings": findings,
        "grid": grid,
        "gridMax": grid_peak,
    }


# ---------------------------------------------------------------------------
# HTML inspector
# ---------------------------------------------------------------------------

_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__PG_TITLE__</title>
<style>
  :root {
    --bg: #070b14;
    --panel: #0f172a;
    --panel-2: #0b1220;
    --line: #1e293b;
    --line-2: #334155;
    --text: #e2e8f0;
    --dim: #94a3b8;
    --accent: #22d3ee;
    --amber: #f59e0b;
    --red: #f43f5e;
    --green: #34d399;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; height: 100%;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Ubuntu,
                 "Helvetica Neue", Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  .pg-shell {
    display: flex; flex-direction: column;
    height: 100vh; min-height: 640px; max-height: 1400px;
    padding: 10px; gap: 10px;
  }
  .pg-head {
    display: flex; align-items: center; gap: 12px;
    background: var(--panel); border: 1px solid var(--line);
    border-radius: 12px; padding: 10px 14px; flex: 0 0 auto;
  }
  .pg-brand {
    display: flex; align-items: center; gap: 8px;
    font-weight: 800; letter-spacing: .14em; font-size: 12px;
  }
  .pg-brand .dot {
    width: 10px; height: 10px; border-radius: 50%;
    background: var(--accent); box-shadow: 0 0 12px var(--accent);
  }
  .pg-brand .sub { color: var(--dim); font-weight: 600; letter-spacing: .06em; }
  .pg-file {
    flex: 1 1 auto; min-width: 0; overflow: hidden;
    text-overflow: ellipsis; white-space: nowrap;
    color: var(--dim); font-size: 12px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  .pg-meta { color: #64748b; font-size: 11px; white-space: nowrap; }
  .pg-verdict {
    flex: 0 0 auto; font-size: 12px; font-weight: 800; letter-spacing: .1em;
    padding: 5px 12px; border-radius: 999px;
    background: rgba(148,163,184,.12); color: var(--dim);
    border: 1px solid rgba(148,163,184,.25);
  }
  .pg-verdict.pass { color: var(--green); border-color: rgba(52,211,153,.45); background: rgba(52,211,153,.10); }
  .pg-verdict.warn { color: var(--amber); border-color: rgba(245,158,11,.45); background: rgba(245,158,11,.10); }
  .pg-verdict.fail { color: var(--red); border-color: rgba(244,63,94,.5); background: rgba(244,63,94,.12); }

  .pg-main {
    flex: 1 1 auto; min-height: 0;
    display: grid; grid-template-columns: minmax(0, 1fr) 310px; gap: 10px;
  }
  .pg-stage {
    position: relative; min-height: 260px;
    display: flex; align-items: center; justify-content: center;
    background: radial-gradient(120% 120% at 50% 0%, #0b1220 0%, #070b14 70%);
    border: 1px solid var(--line); border-radius: 14px; overflow: hidden;
  }
  #bed { display: block; }

  .pg-side {
    display: flex; flex-direction: column; gap: 8px; min-height: 0;
  }
  .panel {
    background: var(--panel); border: 1px solid var(--line);
    border-radius: 12px; padding: 8px 10px; min-height: 0;
  }
  .panel-title {
    font-size: 10px; letter-spacing: .14em; text-transform: uppercase;
    color: #64748b; font-weight: 700; margin-bottom: 6px;
  }
  .hud {
    display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 6px 8px;
  }
  .metric {
    display: flex; align-items: baseline; justify-content: space-between;
    gap: 6px; background: var(--panel-2); border-radius: 8px; padding: 5px 8px;
  }
  .metric b {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 13px; font-weight: 700; color: #f1f5f9;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .metric span { font-size: 9px; letter-spacing: .08em; color: #64748b; text-transform: uppercase; white-space: nowrap; }
  .hud .metric.wide { grid-column: span 2; }

  .tower { flex: 0 0 auto; height: 132px; display: flex; flex-direction: column; }
  .tower .canvas-wrap { position: relative; flex: 1 1 auto; min-height: 0; }
  #tower { position: absolute; inset: 0; width: 100%; height: 100%; }

  .logwrap { flex: 1 1 34%; display: flex; flex-direction: column; min-height: 90px; }
  #log {
    flex: 1 1 auto; min-height: 0; overflow-y: auto;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 10.5px; line-height: 1.45; display: flex; flex-direction: column; gap: 3px;
  }
  #log::-webkit-scrollbar, #findings::-webkit-scrollbar { width: 8px; }
  #log::-webkit-scrollbar-thumb, #findings::-webkit-scrollbar-thumb { background: #1e293b; border-radius: 8px; }
  .log-row { display: flex; gap: 6px; align-items: flex-start; color: var(--dim); }
  .log-badge {
    flex: 0 0 auto; font-size: 8.5px; font-weight: 800; letter-spacing: .06em;
    padding: 1px 5px; border-radius: 4px; background: #1e293b; color: #94a3b8;
  }
  .log-row.warn .log-badge { background: rgba(245,158,11,.18); color: var(--amber); }
  .log-row.fail .log-badge { background: rgba(244,63,94,.2); color: #fb7185; }
  .log-row.tool .log-badge { background: rgba(167,139,250,.18); color: #c4b5fd; }
  .log-row.info .log-badge { background: rgba(34,211,238,.14); color: var(--accent); }

  .findwrap { flex: 1 1 40%; display: flex; flex-direction: column; min-height: 90px; }
  #findings { flex: 1 1 auto; min-height: 0; overflow-y: auto; display: flex; flex-direction: column; gap: 6px; }
  .card {
    border: 1px solid var(--line); border-left-width: 3px; border-radius: 8px;
    padding: 6px 8px; background: var(--panel-2); cursor: pointer;
    transition: transform .08s ease, border-color .12s ease;
  }
  .card:hover { transform: translateX(2px); border-color: var(--line-2); }
  .card .code { font-size: 11px; font-weight: 800; letter-spacing: .04em; }
  .card .where { font-size: 9.5px; color: #64748b; margin-left: 6px; font-weight: 600; }
  .card .msg { font-size: 10.5px; color: var(--dim); margin-top: 2px; }
  .card .fix { font-size: 10px; color: #64748b; margin-top: 2px; font-style: italic; }
  .card.fail { border-left-color: var(--red); }
  .card.fail .code { color: #fb7185; }
  .card.warn { border-left-color: var(--amber); }
  .card.warn .code { color: #fbbf24; }
  .card.swap { border-left-color: #a78bfa; }
  .card.swap .code { color: #c4b5fd; }
  .card.info { border-left-color: var(--accent); }
  .card.info .code { color: var(--accent); }
  .card.active { box-shadow: 0 0 0 1px rgba(34,211,238,.55) inset; }
  .empty { color: #475569; font-size: 11px; padding: 4px; }

  .pg-controls {
    flex: 0 0 auto; display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
    background: var(--panel); border: 1px solid var(--line);
    border-radius: 12px; padding: 8px 10px;
  }
  button {
    font-family: inherit; font-size: 11px; font-weight: 700; letter-spacing: .04em;
    color: var(--text); background: #131c2e; border: 1px solid var(--line-2);
    border-radius: 8px; padding: 7px 11px; cursor: pointer;
    transition: background .12s ease, border-color .12s ease, transform .06s ease;
  }
  button:hover { background: #1b2740; border-color: #475569; }
  button:active { transform: scale(.97); }
  button.primary { background: rgba(34,211,238,.13); border-color: rgba(34,211,238,.5); color: #a5f3fc; }
  .pills { display: flex; gap: 5px; flex-wrap: wrap; }
  .pill { padding: 6px 9px; border-radius: 999px; font-size: 10.5px; }
  .pill.active { background: rgba(34,211,238,.18); border-color: rgba(34,211,238,.65); color: #a5f3fc; }
  .pill.crazy { border-color: rgba(244,63,94,.5); color: #fda4af; }
  .pill.crazy.active { background: rgba(244,63,94,.18); border-color: rgba(244,63,94,.8); }
  .tog { display: flex; align-items: center; gap: 6px; font-size: 10.5px; color: var(--dim); cursor: pointer; user-select: none; }
  .tog input { accent-color: #22d3ee; width: 13px; height: 13px; cursor: pointer; }
  .scrub-wrap { flex: 0 0 auto; display: flex; align-items: center; gap: 10px;
    background: var(--panel); border: 1px solid var(--line); border-radius: 12px; padding: 7px 12px; }
  .scrub-wrap input[type=range] { flex: 1 1 auto; accent-color: #22d3ee; height: 18px; cursor: pointer; }
  .scrub-wrap .frame { font-family: ui-monospace, monospace; font-size: 10px; color: #64748b; white-space: nowrap; }

  @media (max-width: 880px) {
    .pg-shell { height: auto; min-height: 100vh; }
    .pg-main { grid-template-columns: 1fr; }
    .pg-side { flex-direction: row; flex-wrap: wrap; }
    .pg-side .panel { flex: 1 1 220px; }
    .pg-stage { min-height: 320px; }
    .pg-head .pg-meta { display: none; }
  }
</style>
</head>
<body>
<div class="pg-shell">
  <header class="pg-head">
    <div class="pg-brand"><span class="dot"></span>PRINTGUARD<span class="sub">Nozzy Inspector</span></div>
    <div class="pg-file" title="__PG_SOURCE__">__PG_SOURCE__</div>
    <div class="pg-meta">__PG_META__</div>
    <div class="pg-verdict __PG_VCLASS__">__PG_VERDICT__</div>
  </header>

  <main class="pg-main">
    <section class="pg-stage" id="stage"><canvas id="bed"></canvas></section>
    <aside class="pg-side">
      <div class="panel hud" id="hud">
        <div class="metric"><b id="hudLayer">0</b><span>Layer</span></div>
        <div class="metric"><b id="hudClear">0</b><span>Min clear mm</span></div>
        <div class="metric"><b id="hudX">0.0</b><span>X mm</span></div>
        <div class="metric"><b id="hudY">0.0</b><span>Y mm</span></div>
        <div class="metric"><b id="hudZ">0.0</b><span>Z mm</span></div>
        <div class="metric"><b id="hudSpeed">0</b><span>Speed mm/s</span></div>
        <div class="metric wide"><b id="hudFlow">0.00</b><span>Flow mm3/s</span></div>
      </div>
      <div class="panel tower">
        <div class="panel-title">Z Tower</div>
        <div class="canvas-wrap"><canvas id="tower"></canvas></div>
      </div>
      <div class="panel logwrap">
        <div class="panel-title">Comic Event Log</div>
        <div id="log"></div>
      </div>
      <div class="panel findwrap">
        <div class="panel-title">Findings <span id="fcount"></span></div>
        <div id="findings"></div>
      </div>
    </aside>
  </main>

  <footer class="pg-controls">
    <button id="playBtn" class="primary">Pause</button>
    <div class="pills" id="pills">
      <button class="pill" data-mult="1">1x</button>
      <button class="pill" data-mult="5">5x</button>
      <button class="pill active" data-mult="25">25x</button>
      <button class="pill" data-mult="100">100x</button>
      <button class="pill crazy" data-mult="500">GO CRAZY 500x</button>
    </div>
    <button id="jumpBtn">Jump to Next Crash</button>
    <label class="tog"><input type="checkbox" id="autoSlow" checked><span>Auto-Slow on Crashes</span></label>
    <label class="tog"><input type="checkbox" id="zonesTog" checked><span>Show 4-Zone Head + Gantry</span></label>
  </footer>

  <div class="scrub-wrap">
    <span class="frame" id="frameLabel">frame 0</span>
    <input id="scrub" type="range" min="0" max="0" value="0" step="1" aria-label="Layer scrubber">
  </div>
</div>

<script id="pg-data" type="application/json">__PG_DATA__</script>
<script>
(function () {
  'use strict';

  var DATA = JSON.parse(document.getElementById('pg-data').textContent);
  // Frames are SimulationResult.animation_trace records, pre-sorted by layer.
  var FR = DATA.frames || [];
  var N = FR.length;
  var BED = DATA.bed || { x: 256, y: 256 };
  var META = DATA.meta || {};
  var ZONES = DATA.zones || [];
  var GRID = DATA.grid || [];
  var GRID_MAX = DATA.gridMax || 0;
  var FIND = DATA.findings || [];
  var TOOL = ['#22d3ee', '#fbbf24', '#34d399', '#fb7185', '#a78bfa', '#f472b6'];
  var SEV_COLOR = { FAIL: '#f43f5e', WARN: '#f59e0b', SWAP: '#a78bfa', INFO: '#38bdf8' };
  var ZONE_TINT = ['rgba(56,189,248,ALPHA)', 'rgba(52,211,153,ALPHA)',
                   'rgba(251,191,36,ALPHA)', 'rgba(167,139,250,ALPHA)'];

  if (!ZONES.length) {
    ZONES = [{ name: 'toolhead', z_min_mm: 0, z_max_mm: 12,
               dx_neg_mm: 43, dx_pos_mm: 43, dy_neg_mm: 43, dy_pos_mm: 43 }];
  }

  var bedCv = document.getElementById('bed');
  var bedCtx = bedCv.getContext('2d');
  var towerCv = document.getElementById('tower');
  var towerCtx = towerCv.getContext('2d');
  var baseCv = document.createElement('canvas');
  var baseCtx = baseCv.getContext('2d');
  var settledCv = document.createElement('canvas');
  var settledCtx = settledCv.getContext('2d');

  var stage = document.getElementById('stage');
  var logEl = document.getElementById('log');
  var findEl = document.getElementById('findings');
  var scrub = document.getElementById('scrub');
  var frameLabel = document.getElementById('frameLabel');
  var playBtn = document.getElementById('playBtn');
  var hudLayer = document.getElementById('hudLayer');
  var hudClear = document.getElementById('hudClear');
  var hudX = document.getElementById('hudX');
  var hudY = document.getElementById('hudY');
  var hudZ = document.getElementById('hudZ');
  var hudSpeed = document.getElementById('hudSpeed');
  var hudFlow = document.getElementById('hudFlow');

  var dpr = Math.max(1, Math.min(2, window.devicePixelRatio || 1));
  var W = 560, H = 560;
  var map = { s: 1, ox: 0, oy: 0, w: 0, h: 0 };

  var idx = 0, acc = 0, playing = true, mult = 25;
  var autoslow = true, showZones = true;
  var minLayer = N ? FR[0].l : 0;
  var settledLayer = -1;
  var slowUntil = 0, shakeUntil = 0, failUntil = 0;
  var bubble = null, lastFailIdx = -1, lastWarnCode = null;
  var sparks = [], squiggles = [];
  var ranges = {};
  var lastTs = 0, hudTick = 0;
  var CUR = { x: 0, y: 0, z: 0, l: 0, spd: 0, flw: 0, tr: 0, sev: null, code: null };

  for (var ri = 0; ri < N; ri++) {
    var rl = FR[ri].l;
    if (!Object.prototype.hasOwnProperty.call(ranges, rl)) ranges[rl] = [ri, ri];
    ranges[rl][1] = ri + 1;
  }

  // -- geometry ----------------------------------------------------------
  function computeMap() {
    var pad = 20;
    var s = Math.min((W - pad * 2) / BED.x, (H - pad * 2) / BED.y);
    var w = BED.x * s, h = BED.y * s;
    map = { s: s, ox: (W - w) / 2, oy: (H - h) / 2, w: w, h: h };
  }
  function wx(x) { return map.ox + x * map.s; }
  function wy(y) { return map.oy + (BED.y - y) * map.s; }

  function rr(c, x, y, w, h, r) {
    var rad = Math.min(r, Math.abs(w) / 2, Math.abs(h) / 2);
    c.beginPath();
    c.moveTo(x + rad, y);
    c.lineTo(x + w - rad, y);
    c.quadraticCurveTo(x + w, y, x + w, y + rad);
    c.lineTo(x + w, y + h - rad);
    c.quadraticCurveTo(x + w, y + h, x + w - rad, y + h);
    c.lineTo(x + rad, y + h);
    c.quadraticCurveTo(x, y + h, x, y + h - rad);
    c.lineTo(x, y + rad);
    c.quadraticCurveTo(x, y, x + rad, y);
    c.closePath();
  }

  // -- colour ramp (mirrors the PNG palette) -----------------------------
  var RAMP = [[0, [68, 1, 84]], [0.22, [59, 82, 139]], [0.45, [33, 145, 140]],
              [0.68, [94, 201, 98]], [0.85, [233, 213, 60]], [1, [255, 146, 43]]];
  function rampRGB(t) {
    t = Math.max(0, Math.min(1, t));
    var i = 0;
    while (i < RAMP.length - 2 && t > RAMP[i + 1][0]) i++;
    var a = RAMP[i], b = RAMP[i + 1];
    var span = (b[0] - a[0]) || 1;
    var f = (t - a[0]) / span;
    return [
      Math.round(a[1][0] + (b[1][0] - a[1][0]) * f),
      Math.round(a[1][1] + (b[1][1] - a[1][1]) * f),
      Math.round(a[1][2] + (b[1][2] - a[1][2]) * f)
    ];
  }

  // -- static bed layer --------------------------------------------------
  function refreshBase() {
    baseCv.width = Math.round(W * dpr);
    baseCv.height = Math.round(H * dpr);
    baseCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    baseCtx.clearRect(0, 0, W, H);
    computeMap();
    var c = baseCtx;

    c.fillStyle = '#0b1220';
    rr(c, 1, 1, W - 2, H - 2, 16);
    c.fill();

    c.fillStyle = '#0f172a';
    c.fillRect(map.ox, map.oy, map.w, map.h);

    // printed-height glow, pre-rendered once per resize
    if (GRID.length && GRID_MAX > 0) {
      var rows = GRID.length, cols = GRID[0].length;
      var cw = map.w / cols, ch = map.h / rows;
      for (var r = 0; r < rows; r++) {
        for (var col = 0; col < cols; col++) {
          var v = GRID[r][col];
          if (!v || v <= 0.01) continue;
          var rgb = rampRGB(Math.pow(v / GRID_MAX, 0.62));
          c.fillStyle = 'rgba(' + rgb[0] + ',' + rgb[1] + ',' + rgb[2] + ',0.55)';
          c.fillRect(map.ox + col * cw, map.oy + (rows - 1 - r) * ch,
                     cw + 0.6, ch + 0.6);
        }
      }
    }

    var step = Math.max(BED.x, BED.y) <= 320 ? 10 : 20;
    c.lineWidth = 1;
    for (var xmm = step; xmm < BED.x - 0.001; xmm += step) {
      c.strokeStyle = (xmm % 50 === 0) ? 'rgba(71,85,105,0.55)' : 'rgba(51,65,85,0.32)';
      c.beginPath();
      c.moveTo(wx(xmm), map.oy);
      c.lineTo(wx(xmm), map.oy + map.h);
      c.stroke();
    }
    for (var ymm = step; ymm < BED.y - 0.001; ymm += step) {
      c.strokeStyle = (ymm % 50 === 0) ? 'rgba(71,85,105,0.55)' : 'rgba(51,65,85,0.32)';
      c.beginPath();
      c.moveTo(map.ox, wy(ymm));
      c.lineTo(map.ox + map.w, wy(ymm));
      c.stroke();
    }

    c.strokeStyle = '#334155';
    c.lineWidth = 1.5;
    c.strokeRect(map.ox + 0.5, map.oy + 0.5, map.w - 1, map.h - 1);
  }

  // -- settled (previous layer) canvas -----------------------------------
  function seg(c, f, alpha, width, glow) {
    var t = Math.abs(f.tr | 0) % TOOL.length;
    c.globalAlpha = alpha;
    c.strokeStyle = TOOL[t];
    c.lineWidth = width;
    c.lineCap = 'round';
    if (glow) { c.shadowColor = TOOL[t]; c.shadowBlur = glow; }
    c.beginPath();
    c.moveTo(wx(f.x0), wy(f.y0));
    c.lineTo(wx(f.x1), wy(f.y1));
    c.stroke();
    if (glow) { c.shadowBlur = 0; c.shadowColor = 'transparent'; }
    c.globalAlpha = 1;
  }

  function resetSettled() {
    settledCv.width = Math.round(W * dpr);
    settledCv.height = Math.round(H * dpr);
    settledCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    settledCtx.clearRect(0, 0, W, H);
    settledLayer = minLayer;
  }

  function ensureSettled(L) {
    if (settledLayer < 0) resetSettled();
    if (L < settledLayer) resetSettled();
    while (settledLayer < L) {
      var range = ranges[settledLayer];
      if (range) {
        for (var i = range[0]; i < range[1]; i++) {
          seg(settledCtx, FR[i], 0.30, 1.05, 0);
        }
      }
      settledLayer++;
    }
  }

  // -- particles ---------------------------------------------------------
  function spawnSparks(x, y, now) {
    for (var i = 0; i < 18; i++) {
      var ang = Math.random() * Math.PI * 2;
      var spd = 40 + Math.random() * 130;
      sparks.push({
        x: x, y: y,
        vx: Math.cos(ang) * spd, vy: Math.sin(ang) * spd - 40,
        life: 0.55 + Math.random() * 0.5,
        max: 1.05,
        color: Math.random() < 0.5 ? '#fbbf24' : '#f43f5e',
        size: 1.5 + Math.random() * 2.2
      });
    }
  }

  function spawnSquiggles(x, y) {
    for (var s = 0; s < 3; s++) {
      var pts = [];
      var ang = Math.random() * Math.PI * 2;
      var px = x, py = y;
      for (var p = 0; p < 5; p++) {
        px += Math.cos(ang) * (6 + Math.random() * 12);
        py += Math.sin(ang) * (6 + Math.random() * 12);
        pts.push([px, py]);
        ang += (Math.random() - 0.5) * 1.5;
      }
      squiggles.push({
        pts: pts,
        life: 1.6 + Math.random() * 0.8,
        max: 2.4,
        color: Math.random() < 0.5 ? '#fb923c' : '#e879f9'
      });
    }
  }

  function updateParticles(dt) {
    var i;
    for (i = sparks.length - 1; i >= 0; i--) {
      var s = sparks[i];
      s.x += s.vx * dt;
      s.y += s.vy * dt;
      s.vy += 220 * dt;
      s.vx *= 0.985;
      s.life -= dt;
      if (s.life <= 0) sparks.splice(i, 1);
    }
    for (i = squiggles.length - 1; i >= 0; i--) {
      squiggles[i].life -= dt;
      if (squiggles[i].life <= 0) squiggles.splice(i, 1);
    }
  }

  function drawParticles(c) {
    var i, p;
    c.save();
    for (i = 0; i < squiggles.length; i++) {
      var sq = squiggles[i];
      c.globalAlpha = Math.max(0, Math.min(1, sq.life / sq.max)) * 0.85;
      c.strokeStyle = sq.color;
      c.lineWidth = 2.4;
      c.lineCap = 'round';
      c.beginPath();
      c.moveTo(sq.pts[0][0], sq.pts[0][1]);
      for (p = 1; p < sq.pts.length - 1; p++) {
        var mx = (sq.pts[p][0] + sq.pts[p + 1][0]) / 2;
        var my = (sq.pts[p][1] + sq.pts[p + 1][1]) / 2;
        c.quadraticCurveTo(sq.pts[p][0], sq.pts[p][1], mx, my);
      }
      c.stroke();
    }
    for (i = 0; i < sparks.length; i++) {
      var sp = sparks[i];
      c.globalAlpha = Math.max(0, Math.min(1, sp.life / sp.max));
      c.fillStyle = sp.color;
      c.beginPath();
      c.arc(sp.x, sp.y, sp.size, 0, Math.PI * 2);
      c.fill();
    }
    c.restore();
    c.globalAlpha = 1;
  }

  // -- Nozzy -------------------------------------------------------------
  function drawNozzy(c, x, y, state, now) {
    var bob = Math.sin(now / 360) * 1.6;
    var hy = y - 20 + bob;
    c.save();

    c.globalAlpha = 0.28;
    c.fillStyle = state === 'fail' ? '#f43f5e' : (state === 'warn' ? '#f59e0b' : '#22d3ee');
    c.beginPath();
    c.arc(x, y, 13, 0, Math.PI * 2);
    c.fill();
    c.globalAlpha = 1;

    c.fillStyle = '#94a3b8';
    c.beginPath();
    c.moveTo(x - 6, hy + 9);
    c.lineTo(x + 6, hy + 9);
    c.lineTo(x, y + 3);
    c.closePath();
    c.fill();

    var grad = c.createRadialGradient(x - 4, hy - 5, 2, x, hy, 15);
    grad.addColorStop(0, '#ffffff');
    grad.addColorStop(1, '#cbd5e1');
    c.fillStyle = grad;
    c.beginPath();
    c.arc(x, hy, 13, 0, Math.PI * 2);
    c.fill();
    c.strokeStyle = '#0f172a';
    c.lineWidth = 1.6;
    c.stroke();

    c.strokeStyle = '#0f172a';
    c.fillStyle = '#0f172a';
    c.lineWidth = 1.8;
    c.lineCap = 'round';

    if (state === 'fail') {
      [-5, 5].forEach(function (ox) {
        c.beginPath();
        c.moveTo(x + ox - 2.6, hy - 4.6);
        c.lineTo(x + ox + 2.6, hy + 0.4);
        c.moveTo(x + ox + 2.6, hy - 4.6);
        c.lineTo(x + ox - 2.6, hy + 0.4);
        c.stroke();
      });
      c.beginPath();
      c.moveTo(x - 4, hy + 6.5);
      c.quadraticCurveTo(x - 2, hy + 4.8, x, hy + 6.5);
      c.quadraticCurveTo(x + 2, hy + 8.2, x + 4, hy + 6.5);
      c.stroke();
    } else if (state === 'warn') {
      [-5, 5].forEach(function (ox) {
        c.fillStyle = '#ffffff';
        c.beginPath();
        c.arc(x + ox, hy - 2.2, 3.6, 0, Math.PI * 2);
        c.fill();
        c.strokeStyle = '#0f172a';
        c.lineWidth = 1.1;
        c.stroke();
        c.fillStyle = '#0f172a';
        c.beginPath();
        c.arc(x + ox, hy - 2.2, 1.5, 0, Math.PI * 2);
        c.fill();
      });
      c.fillStyle = '#0f172a';
      c.beginPath();
      c.arc(x, hy + 6, 2.1, 0, Math.PI * 2);
      c.fill();
      // animated blue sweat drop
      var drop = (Math.sin(now / 240) + 1) / 2;
      c.fillStyle = 'rgba(56,189,248,0.95)';
      c.beginPath();
      c.arc(x + 11.5, hy - 6 + drop * 6, 2.2, 0, Math.PI * 2);
      c.fill();
      c.beginPath();
      c.moveTo(x + 11.5, hy - 11 + drop * 6);
      c.lineTo(x + 9.6, hy - 6.4 + drop * 6);
      c.lineTo(x + 13.4, hy - 6.4 + drop * 6);
      c.closePath();
      c.fill();
    } else {
      var blink = (now % 3600) > 3400;
      if (blink) {
        c.beginPath();
        c.moveTo(x - 7, hy - 2);
        c.lineTo(x - 3, hy - 2);
        c.moveTo(x + 3, hy - 2);
        c.lineTo(x + 7, hy - 2);
        c.stroke();
      } else {
        c.beginPath();
        c.arc(x - 5, hy - 0.4, 3.2, Math.PI * 1.15, Math.PI * 1.85);
        c.stroke();
        c.beginPath();
        c.arc(x + 5, hy - 0.4, 3.2, Math.PI * 1.15, Math.PI * 1.85);
        c.stroke();
      }
      c.beginPath();
      c.arc(x, hy + 3.4, 3.6, Math.PI * 0.18, Math.PI * 0.82);
      c.stroke();
    }
    c.restore();
  }

  function bubbleText(code) {
    code = String(code || '').toUpperCase();
    if (code.indexOf('OUT_OF_BOUNDS') >= 0) return 'BOOM!';
    if (code.indexOf('FLOATING') >= 0) return 'SPAGHETTI!';
    if (code.indexOf('COLLISION') >= 0) return 'BONK!';
    if (code.indexOf('TIGHT') >= 0) return 'whoa!';
    return 'BONK!';
  }

  function drawBubble(c, x, y, now) {
    if (!bubble) return;
    var age = (now - bubble.born) / 1300;
    if (age >= 1) { bubble = null; return; }
    var alpha = age < 0.12 ? age / 0.12 : (age > 0.75 ? (1 - age) / 0.25 : 1);
    var pop = age < 0.18 ? 0.7 + age / 0.18 * 0.3 : 1;
    c.save();
    c.globalAlpha = Math.max(0, Math.min(1, alpha));
    c.font = '800 15px -apple-system, "Segoe UI", Roboto, Arial, sans-serif';
    var tw = c.measureText(bubble.text).width;
    var bw = tw + 22, bh = 30;
    var bx = x - bw / 2, by = y - 74 - Math.sin(Math.min(1, age * 3) * Math.PI) * 4;
    c.translate(x, by + bh / 2);
    c.scale(pop, pop);
    c.translate(-x, -(by + bh / 2));
    c.fillStyle = '#fef3c7';
    c.strokeStyle = '#f59e0b';
    c.lineWidth = 2;
    rr(c, bx, by, bw, bh, 10);
    c.fill();
    c.stroke();
    c.beginPath();
    c.moveTo(x - 6, by + bh);
    c.lineTo(x, by + bh + 9);
    c.lineTo(x + 6, by + bh);
    c.closePath();
    c.fillStyle = '#fef3c7';
    c.fill();
    c.strokeStyle = '#f59e0b';
    c.stroke();
    c.fillStyle = '#7c2d12';
    c.textAlign = 'center';
    c.textBaseline = 'middle';
    c.fillText(bubble.text, x, by + bh / 2 + 1);
    c.restore();
    c.globalAlpha = 1;
  }

  // -- scene -------------------------------------------------------------
  function nodePos() {
    var a = FR[idx] || FR[0] || { x1: 0, y1: 0, z1: 0, l: 0, spd: 0, flw: 0, tr: 0, sev: null, code: null };
    var b = FR[Math.min(N - 1, idx + 1)] || a;
    var f = playing ? Math.min(1, acc) : 0;
    return {
      x: a.x1 + (b.x1 - a.x1) * f,
      y: a.y1 + (b.y1 - a.y1) * f,
      z: a.z1 + (b.z1 - a.z1) * f,
      l: a.l, spd: a.spd, flw: a.flw, tr: a.tr, sev: a.sev, code: a.code
    };
  }

  function drawZones(c, x, y) {
    for (var i = 0; i < ZONES.length; i++) {
      var z = ZONES[i];
      var x0 = wx(x - (z.dx_neg_mm || 0));
      var x1 = wx(x + (z.dx_pos_mm || 0));
      var yTop = wy(y + (z.dy_pos_mm || 0));
      var yBot = wy(y - (z.dy_neg_mm || 0));
      var tint = ZONE_TINT[i % ZONE_TINT.length];
      c.fillStyle = tint.replace('ALPHA', '0.08');
      c.fillRect(Math.min(x0, x1), Math.min(yTop, yBot),
                 Math.abs(x1 - x0), Math.abs(yBot - yTop));
      c.strokeStyle = tint.replace('ALPHA', '0.55');
      c.lineWidth = 1;
      c.setLineDash([4, 4]);
      c.strokeRect(Math.min(x0, x1) + 0.5, Math.min(yTop, yBot) + 0.5,
                   Math.abs(x1 - x0), Math.abs(yBot - yTop));
      c.setLineDash([]);
    }
    // Y rail (translates with the bed) and X gantry bar
    var py = wy(y), px = wx(x);
    c.fillStyle = 'rgba(148,163,184,0.82)';
    rr(c, map.ox - 12, py - 3, map.w + 24, 6, 3);
    c.fill();
    c.fillStyle = 'rgba(203,213,225,0.72)';
    rr(c, px - 3, map.oy - 12, 6, map.h + 24, 3);
    c.fill();
    c.fillStyle = '#e2e8f0';
    rr(c, px - 9, py - 9, 18, 18, 5);
    c.fill();
    c.strokeStyle = '#0f172a';
    c.lineWidth = 1.4;
    c.stroke();
  }

  function drawScene(now) {
    var c = bedCtx;
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, W, H);

    var shake = 0;
    if (now < shakeUntil) shake = 5 * ((shakeUntil - now) / 420);
    c.save();
    if (shake > 0.2) {
      c.translate((Math.random() * 2 - 1) * shake, (Math.random() * 2 - 1) * shake);
    }

    c.drawImage(baseCv, 0, 0, W, H);
    c.drawImage(settledCv, 0, 0, W, H);

    var L = FR[idx] ? FR[idx].l : minLayer;
    var range = ranges[L];
    if (range) {
      var start = range[0];
      var end = Math.min(idx, range[1] - 1);
      for (var i = start; i <= end; i++) {
        seg(c, FR[i], 0.9, 2.2, i === idx ? 10 : 0);
      }
    }

    var pos = nodePos();
    CUR = pos;

    if (showZones) drawZones(c, pos.x, pos.y);

    // Nozzy marker ring on the bed
    c.globalAlpha = 0.5;
    c.strokeStyle = '#22d3ee';
    c.lineWidth = 1.2;
    c.beginPath();
    c.arc(wx(pos.x), wy(pos.y), 10, 0, Math.PI * 2);
    c.stroke();
    c.globalAlpha = 1;

    var state = (now < failUntil) ? 'fail'
      : ((pos.sev === 'WARN' || pos.sev === 'SWAP') ? 'warn' : 'ok');
    drawNozzy(c, wx(pos.x), wy(pos.y), state, now);
    drawParticles(c);
    drawBubble(c, wx(pos.x), wy(pos.y), now);

    c.restore();

    if ((now - hudTick) > 90) {
      hudTick = now;
      updateHud(pos);
    }
  }

  // -- tower -------------------------------------------------------------
  function drawTower(now) {
    var tw = towerCv.clientWidth || 60;
    var th = towerCv.clientHeight || 110;
    towerCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    towerCtx.clearRect(0, 0, tw, th);
    var c = towerCtx;
    var top = 14, bot = th - 16;
    var maxZ = META.maxZ || 1;
    var frac = Math.max(0, Math.min(1, (CUR.z || 0) / (maxZ || 1)));
    var y = bot - frac * (bot - top);

    c.fillStyle = '#0b1220';
    rr(c, tw / 2 - 9, top, 18, bot - top, 9);
    c.fill();

    var grad = c.createLinearGradient(0, bot, 0, top);
    grad.addColorStop(0, '#0891b2');
    grad.addColorStop(0.6, '#22d3ee');
    grad.addColorStop(1, '#f59e0b');
    c.fillStyle = grad;
    rr(c, tw / 2 - 6, y, 12, Math.max(2, bot - y), 6);
    c.fill();

    c.strokeStyle = 'rgba(148,163,184,0.28)';
    c.lineWidth = 1;
    var ticks = 8;
    for (var t = 0; t <= ticks; t++) {
      var ty = top + (bot - top) * (t / ticks);
      c.beginPath();
      c.moveTo(tw / 2 + 10, ty);
      c.lineTo(tw / 2 + 16, ty);
      c.stroke();
    }

    c.fillStyle = '#e2e8f0';
    c.beginPath();
    c.moveTo(tw / 2 + 14, y);
    c.lineTo(tw / 2 + 24, y - 5);
    c.lineTo(tw / 2 + 24, y + 5);
    c.closePath();
    c.fill();

    c.font = '10px ui-monospace, SFMono-Regular, Menlo, monospace';
    c.textAlign = 'left';
    c.textBaseline = 'middle';
    c.fillStyle = '#94a3b8';
    c.fillText('L ' + (CUR.l | 0), 6, top + 2);
    c.fillStyle = '#64748b';
    c.fillText((CUR.z || 0).toFixed(1), 6, Math.max(top + 2, Math.min(bot, y)));
    c.textAlign = 'center';
    c.fillStyle = '#475569';
    c.fillText('Z', tw / 2, top - 6);
  }

  // -- HUD / log / findings ---------------------------------------------
  function updateHud(pos) {
    hudLayer.textContent = String(pos.l | 0);
    hudX.textContent = (pos.x || 0).toFixed(1);
    hudY.textContent = (pos.y || 0).toFixed(1);
    hudZ.textContent = (pos.z || 0).toFixed(2);
    hudSpeed.textContent = (pos.spd || 0).toFixed(0);
    hudFlow.textContent = (pos.flw || 0).toFixed(2);
    var clear = META.clearance;
    hudClear.textContent = (clear === undefined || clear === null) ? '-' : Number(clear).toFixed(1);
  }

  function logEvent(kind, text) {
    var row = document.createElement('div');
    row.className = 'log-row ' + kind;
    var badge = document.createElement('span');
    badge.className = 'log-badge';
    badge.textContent = kind.toUpperCase();
    var msg = document.createElement('span');
    msg.textContent = text;
    row.appendChild(badge);
    row.appendChild(msg);
    logEl.appendChild(row);
    while (logEl.children.length > 240) logEl.removeChild(logEl.firstChild);
    logEl.scrollTop = logEl.scrollHeight;
  }

  function buildFindings() {
    findEl.innerHTML = '';
    document.getElementById('fcount').textContent = FIND.length ? '(' + FIND.length + ')' : '';
    if (!FIND.length) {
      var empty = document.createElement('div');
      empty.className = 'empty';
      empty.textContent = 'No findings. Clean extrusion all the way.';
      findEl.appendChild(empty);
      return;
    }
    FIND.forEach(function (f, index) {
      var sev = (f.severity || 'INFO').toUpperCase();
      var cls = sev === 'FAIL' ? 'fail' : (sev === 'WARN' ? 'warn' : (sev === 'SWAP' ? 'swap' : 'info'));
      var card = document.createElement('div');
      card.className = 'card ' + cls;
      card.setAttribute('role', 'button');
      card.setAttribute('tabindex', '0');
      card.dataset.index = String(index);

      var head = document.createElement('div');
      var code = document.createElement('span');
      code.className = 'code';
      code.textContent = f.code || sev;
      var where = document.createElement('span');
      where.className = 'where';
      where.textContent = 'L' + (f.layer | 0) +
        (f.x ? '  X' + Number(f.x).toFixed(0) : '') +
        (f.y ? '  Y' + Number(f.y).toFixed(0) : '');
      head.appendChild(code);
      head.appendChild(where);
      card.appendChild(head);

      if (f.message) {
        var msg = document.createElement('div');
        msg.className = 'msg';
        msg.textContent = f.message;
        card.appendChild(msg);
      }
      if (f.suggestion) {
        var fix = document.createElement('div');
        fix.className = 'fix';
        fix.textContent = f.suggestion;
        card.appendChild(fix);
      }

      card.addEventListener('click', function () { seekToFinding(f); });
      card.addEventListener('keydown', function (ev) {
        if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); seekToFinding(f); }
      });
      findEl.appendChild(card);
    });
  }

  function markActiveCard(code, layer) {
    var cards = findEl.querySelectorAll('.card');
    for (var i = 0; i < cards.length; i++) cards[i].classList.remove('active');
    for (var j = 0; j < FIND.length; j++) {
      if (FIND[j].code === code && FIND[j].layer === layer && cards[j]) {
        cards[j].classList.add('active');
        break;
      }
    }
  }

  // -- playback ----------------------------------------------------------
  function curLayer() { return FR[idx] ? FR[idx].l : minLayer; }

  function setPlaying(value) {
    playing = !!value;
    playBtn.textContent = playing ? 'Pause' : 'Play';
    playBtn.classList.toggle('primary', playing);
  }

  function seek(i) {
    idx = Math.max(0, Math.min(N - 1, i | 0));
    acc = 0;
    bubble = null;
    failUntil = 0;
    resetSettled();
    ensureSettled(curLayer());
    scrub.value = String(idx);
    frameLabel.textContent = 'frame ' + idx + ' / ' + Math.max(0, N - 1);
    updateHud(FR[idx] || CUR);
  }

  function trigger(frame, now) {
    bubble = { text: bubbleText(frame.code), born: now };
    failUntil = now + 1300;
    shakeUntil = now + 420;
    var pos = nodePos();
    spawnSparks(wx(pos.x), wy(pos.y), now);
    spawnSquiggles(wx(pos.x), wy(pos.y));
    if (autoslow && playing) slowUntil = now + 1600;
    logEvent('fail', '[' + (frame.code || 'FAIL') + '] layer ' + (frame.l | 0) +
                     ' at X' + (pos.x).toFixed(0) + ' Y' + (pos.y).toFixed(0));
    markActiveCard(frame.code, frame.l);
  }

  function onEnter(i, now) {
    var frame = FR[i];
    if (!frame) return;
    if (frame.sev === 'FAIL' && lastFailIdx !== i) {
      lastFailIdx = i;
      trigger(frame, now);
    } else if (frame.sev === 'WARN' && frame.code !== lastWarnCode) {
      lastWarnCode = frame.code;
      logEvent('warn', '[' + (frame.code || 'WARN') + '] layer ' + (frame.l | 0));
    }
    var prev = FR[i - 1];
    if (prev && prev.tr !== frame.tr) {
      logEvent('tool', 'Toolhead ' + (frame.tr | 0) + ' engaged at layer ' + (frame.l | 0));
    }
    if (i > 0 && frame.l !== prev.l && (frame.l | 0) % 5 === 0) {
      logEvent('info', 'Layer ' + (frame.l | 0) + ' started at Z' + (frame.z1).toFixed(2));
    }
    scrub.value = String(i);
    frameLabel.textContent = 'frame ' + i + ' / ' + Math.max(0, N - 1);
  }

  function jumpToNextCrash() {
    if (!N) return;
    var target = -1;
    for (var i = idx + 1; i < N; i++) {
      if (FR[i].sev === 'FAIL') { target = i; break; }
    }
    if (target < 0) {
      for (var j = 0; j < N; j++) {
        if (FR[j].sev === 'FAIL' && j !== idx) { target = j; break; }
      }
    }
    if (target < 0) {
      for (var k = idx + 1; k < N; k++) {
        if (FR[k].sev === 'WARN') { target = k; break; }
      }
    }
    if (target < 0) {
      logEvent('info', 'No crash ahead. Nozzy is bored.');
      return;
    }
    lastFailIdx = -1;
    setPlaying(false);
    seek(target);
    trigger(FR[target], performance.now());
  }

  function seekToFinding(finding) {
    var target = -1;
    for (var i = 0; i < N; i++) {
      if (FR[i].code === finding.code && FR[i].l === finding.layer) { target = i; break; }
    }
    if (target < 0) {
      for (var j = 0; j < N; j++) {
        if (FR[j].code === finding.code) { target = j; break; }
      }
    }
    if (target < 0) {
      for (var k = 0; k < N; k++) {
        if (FR[k].l >= finding.layer) { target = k; break; }
      }
    }
    if (target < 0) target = 0;
    setPlaying(false);
    seek(target);
    if (FR[target] && FR[target].sev === 'FAIL') {
      trigger(FR[target], performance.now());
    }
    logEvent('info', 'Jumped to ' + (finding.code || 'finding') + ' on layer ' + (finding.layer | 0));
  }

  // -- sizing ------------------------------------------------------------
  function fit() {
    var availW = Math.max(200, stage.clientWidth - 24);
    var availH = Math.max(200, stage.clientHeight - 24);
    W = Math.max(200, Math.min(availW, availH));
    H = W;
    bedCv.style.width = W + 'px';
    bedCv.style.height = H + 'px';
    bedCv.width = Math.round(W * dpr);
    bedCv.height = Math.round(H * dpr);
    bedCtx.setTransform(dpr, 0, 0, dpr, 0, 0);

    var tw = towerCv.parentElement.clientWidth || 60;
    var th = towerCv.parentElement.clientHeight || 100;
    towerCv.width = Math.round(tw * dpr);
    towerCv.height = Math.round(th * dpr);

    refreshBase();
    resetSettled();
    ensureSettled(curLayer());
  }

  // -- main loop ---------------------------------------------------------
  function tick(now) {
    var dt = lastTs ? Math.min(0.05, (now - lastTs) / 1000) : 0.016;
    lastTs = now;

    if (playing && N > 1) {
      var fps = 10 * mult;
      if (now < slowUntil) fps = Math.max(5, fps * 0.06);
      acc += dt * fps;
      var guard = 0;
      while (acc >= 1 && idx < N - 1 && guard < 4000) {
        acc -= 1;
        idx++;
        guard++;
        onEnter(idx, now);
      }
      if (idx >= N - 1 && acc >= 0) {
        acc = 0;
        setPlaying(false);
      }
    }

    ensureSettled(curLayer());
    updateParticles(dt);
    drawScene(now);
    drawTower(now);

    requestAnimationFrame(tick);
  }

  // -- wiring ------------------------------------------------------------
  playBtn.addEventListener('click', function () {
    if (!playing && idx >= N - 1) seek(0);
    setPlaying(!playing);
  });

  document.querySelectorAll('.pill').forEach(function (pill) {
    pill.addEventListener('click', function () {
      mult = Number(pill.dataset.mult) || 1;
      document.querySelectorAll('.pill').forEach(function (p) { p.classList.remove('active'); });
      pill.classList.add('active');
      logEvent('info', 'Playback speed ' + mult + 'x');
    });
  });

  document.getElementById('jumpBtn').addEventListener('click', jumpToNextCrash);

  document.getElementById('autoSlow').addEventListener('change', function (ev) {
    autoslow = ev.target.checked;
  });
  document.getElementById('zonesTog').addEventListener('change', function (ev) {
    showZones = ev.target.checked;
  });

  scrub.max = String(Math.max(0, N - 1));
  scrub.addEventListener('input', function () {
    setPlaying(false);
    seek(Number(scrub.value));
  });

  window.addEventListener('keydown', function (ev) {
    if (ev.code === 'Space' && ev.target === document.body) {
      ev.preventDefault();
      setPlaying(!playing);
    }
  });

  window.addEventListener('resize', fit);
  if (window.ResizeObserver) {
    try { new ResizeObserver(fit).observe(stage); } catch (err) { /* ignore */ }
  }

  // -- boot --------------------------------------------------------------
  buildFindings();
  fit();
  updateHud(FR[0] || CUR);
  frameLabel.textContent = 'frame 0 / ' + Math.max(0, N - 1);
  logEvent('info', 'Nozzy booted. ' + N + ' animation frames, ' + FIND.length + ' findings.');
  logEvent('info', (META.profile || 'profile') + ' - ' + (META.verdict || 'PASS') +
                    ' - ' + (META.layers | 0) + ' layers');
  if (N) {
    var crashNotes = 0;
    for (var fi = 0; fi < N; fi++) {
      if (FR[fi].sev === 'FAIL') {
        if (crashNotes >= 10) {
          logEvent('fail', 'More crashes ahead - use Jump to Next Crash.');
          break;
        }
        crashNotes++;
        logEvent('fail', 'Crash recorded on layer ' + (FR[fi].l | 0) + ': ' + (FR[fi].code || 'FAIL'));
      }
    }
  }
  requestAnimationFrame(tick);
})();
</script>
</body>
</html>
"""


def render_html_inspector(
    sim: SimulationResult,
    output_path,
    *,
    title: str | None = None,
    source_name: str | None = None,
):
    """Write a standalone HTML5 + Canvas inspector for one simulation.

    The page embeds every frame of ``sim.animation_trace`` and animates the
    Nozzy mascot across the bed with playback controls, a Z tower, a comic
    event log, and clickable finding cards.  It has no external dependency, so
    it works opened from disk and inside a Colab ``IPython.display.HTML`` cell.

    All user-controlled strings are HTML-escaped for markup and the JSON
    payload escapes ``<`` so it cannot terminate the ``<script>`` element.
    """

    payload = _build_payload(sim, title=title, source_name=source_name)
    meta = payload["meta"]
    name = meta["source"] or "(unnamed)"
    verdict = meta["verdict"]
    vclass = verdict.lower() if verdict.lower() in ("pass", "warn", "fail") else ""

    summary = "%s - %d layers - %d moves - est %.0fs" % (
        meta["profile"] or "profile",
        meta["layers"],
        meta["moves"],
        meta["estimated"],
    )

    values = {
        "TITLE": _html.escape(meta["title"]),
        "SOURCE": _html.escape(name),
        "META": _html.escape(summary),
        "VERDICT": _html.escape(verdict),
        "VCLASS": vclass,
        "DATA": _json_for_script(payload),
    }
    # Single pass: user content is never re-scanned for placeholders.
    page = re.sub(
        r"__PG_(TITLE|SOURCE|META|VERDICT|VCLASS|DATA)__",
        lambda match: values[match.group(1)],
        _PAGE,
    )

    path = Path(output_path)
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return path
