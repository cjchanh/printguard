"""Physics contract tests for the printguard 2.5D simulator.

Synthetic jobs are emitted as plain G-code with correct filament-flow maths, so
the assertions exercise the real thresholds: 80 mm/s skins, 6 s layer cooling,
25 mm3/s volumetric flow, 700 mm3 polymer flush, and bed bounds.

Standard library only; skips with an explicit reason while src/printguard is
absent.
"""

from __future__ import annotations

import importlib
import json
import math

import pytest


def _require(module_name):
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:  # pragma: no cover - bare checkout only
        pytest.skip(
            f"{module_name} is not implemented in src/ ({exc})",
            allow_module_level=True,
        )


simulator = _require("printguard.simulator")

PROFILE = "generic_corexy_256"
BED = 256.0
CENTER = BED / 2.0
FILAMENT_AREA = 2.405  # mm^2 cross-section of 1.75 mm filament
LAYER_HEIGHT = 0.2
LINE_WIDTH = 0.45

_MISSING = object()


# --------------------------------------------------------------------------
# result accessors
# --------------------------------------------------------------------------
def _get(obj, *names, default=_MISSING):
    for name in names:
        if isinstance(obj, dict):
            if name in obj:
                return obj[name]
        elif hasattr(obj, name):
            return getattr(obj, name)
    if default is not _MISSING:
        return default
    raise AssertionError(f"expected one of {names!r} on {type(obj).__name__}")


def _findings(result):
    return list(_get(result, "findings", "issues", "diagnostics"))


def _finding_code(finding):
    return str(_get(finding, "code", "kind", "id", "rule")).upper()


def _finding_severity(finding):
    return str(_get(finding, "severity", "level", "status")).upper()


def _has(result, code, severity=None):
    code = code.upper()
    for finding in _findings(result):
        if code in _finding_code(finding):
            if severity is None or _finding_severity(finding).startswith(severity):
                return True
    return False


def _fail_count(result):
    return sum(1 for f in _findings(result) if _finding_severity(f).startswith("FAIL"))


def _verdict(result):
    return str(_get(result, "verdict", "status", "result")).upper()


def _blob(obj):
    try:
        return json.dumps(obj, default=str)
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return repr(obj)


def _simulate(gcode, **extra):
    for name in ("simulate", "simulate_gcode", "analyse", "analyze", "run"):
        fn = getattr(simulator, name, None)
        if callable(fn):
            kwargs = {"profile": PROFILE}
            kwargs.update(extra)
            try:
                return fn(gcode, **kwargs)
            except TypeError:
                return fn(gcode)
    pytest.fail("printguard.simulator exposes no simulation entrypoint")


# --------------------------------------------------------------------------
# synthetic G-code emitter
# --------------------------------------------------------------------------
class Job:
    """Minimal absolute-mode G-code emitter with correct extrusion maths."""

    def __init__(self, feed=1200.0, layer_height=LAYER_HEIGHT, width=LINE_WIDTH):
        self.feed = float(feed)
        self.layer_height = float(layer_height)
        self.width = float(width)
        self.x = 0.0
        self.y = 0.0
        self.e = 0.0
        self.lines = [
            "; printguard synthetic job",
            "M104 S210",
            "M140 S60",
            "M82",
            "G90",
            "G28",
            "G92 E0",
        ]

    def text(self):
        return "\n".join(self.lines) + "\n"

    def comment(self, value):
        self.lines.append(f"; {value}")

    def raw(self, *lines):
        self.lines.extend(lines)

    def z(self, value, feed=600):
        self.lines.append(f"G1 Z{value:.3f} F{feed}")
        self.z_value = float(value)

    def travel(self, x, y, feed=6000):
        self.lines.append(f"G1 X{x:.3f} Y{y:.3f} F{feed}")
        self.x, self.y = float(x), float(y)

    def line(self, x, y, feed=None, width=None, height=None, flow=1.0):
        feed = self.feed if feed is None else float(feed)
        width = self.width if width is None else float(width)
        height = self.layer_height if height is None else float(height)
        distance = math.hypot(x - self.x, y - self.y)
        self.e += distance * width * height * flow / FILAMENT_AREA
        self.lines.append(f"G1 X{x:.3f} Y{y:.3f} E{self.e:.5f} F{feed:.0f}")
        self.x, self.y = float(x), float(y)

    def square(self, size, cx=CENTER, cy=CENTER, feed=None):
        half = size / 2.0
        x0, y0, x1, y1 = cx - half, cy - half, cx + half, cy + half
        self.travel(x0, y0)
        self.line(x1, y0, feed=feed)
        self.line(x1, y1, feed=feed)
        self.line(x0, y1, feed=feed)
        self.line(x0, y0, feed=feed)

    def fill(self, size, step=10.0, cx=CENTER, cy=CENTER, feed=None):
        half = size / 2.0
        offset = -half + step / 2.0
        flip = False
        while offset < half:
            y = cy + offset
            a = cx - half + 2.0
            b = cx + half - 2.0
            if flip:
                a, b = b, a
            self.travel(a, y)
            self.line(b, y, feed=feed)
            offset += step
            flip = not flip


def clean_cube(size=60.0, layers=8, feed=1200.0):
    """A slow, in-bounds cube: ~12 s per layer, light filament, no fast skin."""
    job = Job(feed=feed)
    for index in range(layers):
        job.z(round(LAYER_HEIGHT * (index + 1), 3))
        job.comment("TYPE:Outer wall")
        job.square(size, feed=feed)
        job.comment("TYPE:Internal infill")
        job.fill(size, step=12.0, feed=feed)
    job.comment("TYPE:Top surface")
    job.fill(size, step=8.0, feed=feed)
    return job.text()


def fast_dark_top_skin(size=60.0, layers=6, skin_feed=12000.0):
    """200 mm/s top surface, intended to ripple when the filament is dark."""
    job = Job(feed=1200.0)
    for index in range(layers):
        job.z(round(LAYER_HEIGHT * (index + 1), 3))
        job.comment("TYPE:Outer wall")
        job.square(size, feed=1200.0)
    job.comment("TYPE:Top surface")
    job.fill(size, step=6.0, feed=skin_feed)
    return job.text()


def floating_arch(gap=15.0):
    """A 15 mm extrusion bridge printed with nothing underneath it."""
    job = Job(feed=1200.0)
    for index in range(70):
        job.z(round(LAYER_HEIGHT * (index + 1), 3))
        job.square(10.0, cx=60.0, cy=60.0, feed=1200.0)
    job.z(15.0)
    job.travel(180.0, CENTER)
    job.comment("TYPE:Outer wall")
    job.line(180.0 + gap, CENTER, feed=1200.0)
    return job.text()


def chamfer_column(layers=12, base=120.0, step=0.1):
    """0.1 mm per side per layer: a 0.2 mm overhang step each layer."""
    job = Job(feed=1200.0)
    for index in range(layers):
        job.z(round(LAYER_HEIGHT * (index + 1), 3))
        job.comment("TYPE:Outer wall")
        job.square(base + 2.0 * step * index, feed=1200.0)
    return job.text()


def crash_job():
    """Tall tower plus a low-Z sweep through it, then an impossible gantry Z."""
    job = Job(feed=1200.0)
    for index in range(1, 31):
        job.z(float(index), feed=600)
        job.comment("TYPE:Outer wall")
        job.square(8.0, cx=12.0, cy=12.0, feed=1200.0)
    job.z(1.0, feed=600)
    job.travel(12.0, 12.0)          # head sweeps into the printed tower
    job.raw("G1 Z400.0 F600")       # beyond any 256 mm gantry
    return job.text()


def out_of_bounds_job():
    job = Job(feed=1200.0)
    job.z(LAYER_HEIGHT)
    job.square(40.0, feed=1200.0)
    job.travel(999.0, CENTER)
    return job.text()


def high_flow_job(speed=12000.0, width=0.6, height=0.3):
    """0.6 x 0.3 mm bead at 200 mm/s == 36 mm3/s, over the 25 mm3/s limit."""
    job = Job(feed=speed, width=width, layer_height=height)
    job.z(height)
    job.travel(CENTER - 25.0, CENTER)
    job.comment("TYPE:Outer wall")
    job.line(CENTER + 25.0, CENTER, feed=speed, width=width, height=height)
    return job.text()


def spire_job():
    """2 mm spire; ~8 mm of path at 100 mm/s is far below 6 s of cooling."""
    job = Job(feed=6000.0)
    for index in range(3):
        job.z(round(LAYER_HEIGHT * (index + 1), 3))
        job.square(2.0, feed=6000.0)
    job.z(15.0)
    job.comment("TYPE:Outer wall")
    job.square(2.0, feed=6000.0)
    return job.text()


def low_flush_job():
    """PLA -> PETG swap with only 300 mm3 of purge (L125 * 2.405 = 300.6 mm3)."""
    job = Job(feed=1200.0)
    job.raw(
        "; filament_type = PLA",
        "; filament_type = PETG",
        "; filament: PLA,PETG",
        "M620 S0A",
        "T0",
        "M620.10 A0 L125",
    )
    job.z(LAYER_HEIGHT)
    job.comment("TYPE:Outer wall")
    job.square(40.0, feed=1200.0)
    job.raw("M620 S1A", "T1", "M620.10 A1 L125", "; filament_type = PETG")
    job.z(round(LAYER_HEIGHT * 2, 3))
    job.square(40.0, feed=1200.0)
    return job.text()


# --------------------------------------------------------------------------
# verdict and findings
# --------------------------------------------------------------------------
def test_clean_cube_passes_with_zero_failures():
    result = _simulate(clean_cube())
    assert _verdict(result) == "PASS"
    assert _fail_count(result) == 0
    assert not _has(result, "FLOATING_EXTRUSION", "FAIL")
    assert not _has(result, "OUT_OF_BOUNDS", "FAIL")


def test_fast_dark_top_skin_warns_top_skin_ripple():
    result = _simulate(fast_dark_top_skin(), dark_filament=True)
    assert _has(result, "TOP_SKIN_RIPPLE", "WARN")


def test_light_fast_top_skin_does_not_warn():
    result = _simulate(fast_dark_top_skin(), dark_filament=False)
    assert not _has(result, "TOP_SKIN_RIPPLE", "WARN")


def test_mid_air_arch_flags_floating_extrusion():
    result = _simulate(floating_arch())
    assert _has(result, "FLOATING_EXTRUSION", "FAIL")
    assert _verdict(result) == "FAIL"


def test_small_chamfer_step_passes_cleanly():
    result = _simulate(chamfer_column())
    assert not _has(result, "FLOATING_EXTRUSION")
    assert _verdict(result) == "PASS"
    assert _fail_count(result) == 0


def test_toolhead_or_gantry_crash_is_a_fail():
    result = _simulate(crash_job())
    crashed = _has(result, "COLLISION_TOOLHEAD", "FAIL") or _has(
        result, "COLLISION_GANTRY", "FAIL"
    )
    assert crashed, f"expected a collision finding, got {_blob(_findings(result))}"
    assert _verdict(result) == "FAIL"


def test_out_of_bounds_xy_is_a_fail():
    result = _simulate(out_of_bounds_job())
    assert _has(result, "OUT_OF_BOUNDS", "FAIL")
    assert _verdict(result) == "FAIL"


def test_excessive_volumetric_flow_is_flagged():
    result = _simulate(high_flow_job())
    assert _has(result, "OVER_VOLUMETRIC_FLOW")


def test_allowed_volumetric_flow_is_not_flagged():
    job = Job(feed=2400.0, width=0.45, layer_height=0.2)  # 7.2 mm3/s
    job.z(LAYER_HEIGHT)
    job.travel(CENTER - 25.0, CENTER)
    job.line(CENTER + 25.0, CENTER, feed=2400.0)
    result = _simulate(job.text())
    assert not _has(result, "OVER_VOLUMETRIC_FLOW")


def test_tiny_spire_flags_short_layer_cool_time():
    result = _simulate(spire_job())
    assert _has(result, "SHORT_LAYER_COOL_TIME")


def test_low_flush_polymer_mix_is_flagged():
    result = _simulate(low_flush_job(), materials=("PLA", "PETG"))
    assert _has(result, "LOW_FLUSH_POLYMER_MIX")


def test_high_flush_polymer_mix_is_not_flagged():
    job = Job(feed=1200.0)
    job.raw(
        "; filament_type = PLA",
        "; filament_type = PETG",
        "M620 S0A",
        "T0",
        "M620.10 A0 L900",
    )
    job.z(LAYER_HEIGHT)
    job.square(40.0, feed=1200.0)
    job.raw("M620 S1A", "T1", "M620.10 A1 L900")
    job.z(round(LAYER_HEIGHT * 2, 3))
    job.square(40.0, feed=1200.0)
    result = _simulate(job.text(), materials=("PLA", "PETG"))
    assert not _has(result, "LOW_FLUSH_POLYMER_MIX")


# --------------------------------------------------------------------------
# animation trace
# --------------------------------------------------------------------------
def test_animation_trace_is_populated():
    trace = _get(_simulate(clean_cube()), "animation_trace")
    assert trace, "animation_trace must carry at least one frame"
    assert len(list(trace)) > 0


def test_animation_trace_preserves_crash_events():
    result = _simulate(crash_job())
    trace = _get(result, "animation_trace")
    assert trace
    blob = _blob(trace).upper()
    assert "COLLISION" in blob, f"crash not present in trace: {blob[:400]}"
