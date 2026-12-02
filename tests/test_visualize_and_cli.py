"""Contract tests for printguard rendering (PNG/HTML) and the CLI surface.

PNG files are validated by parsing the signature and the IHDR chunk with
``struct``, so no Pillow or numpy is required. The HTML inspector is checked for
its canvas, embedded animation trace, Nozzy controls, and script-tag escaping.

Standard library only; skips with a clear reason while src/printguard is absent.
"""

from __future__ import annotations

import importlib
import inspect
import json
import struct
import sys
from pathlib import Path

import pytest


def _require(module_name):
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:  # pragma: no cover - bare checkout only
        pytest.skip(
            f"{module_name} is not implemented in src/ ({exc})",
            allow_module_level=True,
        )


visualize = _require("printguard.visualize")
cli = _require("printguard.cli")
simulator = _require("printguard.simulator")

PROFILE = "generic_corexy_256"
BED = 256.0
CENTER = BED / 2.0
FILAMENT_AREA = 2.405
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
REQUIRED_PROFILES = (
    "bambu_p2s",
    "bambu_p1s",
    "bambu_x1c",
    "bambu_a1",
    "bambu_a1_mini",
    "prusa_mk4s",
    "voron_24_350",
    "generic_corexy_256",
)

_MISSING = object()


# --------------------------------------------------------------------------
# accessors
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


def _call(fn, *args, **kwargs):
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):  # pragma: no cover - builtins
        return fn(*args, **kwargs)
    parameters = signature.parameters
    if any(p.kind is p.VAR_KEYWORD for p in parameters.values()):
        return fn(*args, **kwargs)
    return fn(*args, **{k: v for k, v in kwargs.items() if k in parameters})


# --------------------------------------------------------------------------
# synthetic G-code (small, deterministic, in bounds)
# --------------------------------------------------------------------------
class Job:
    def __init__(self, feed=1200.0, width=0.45, height=0.2):
        self.feed = float(feed)
        self.width = float(width)
        self.height = float(height)
        self.x = 0.0
        self.y = 0.0
        self.e = 0.0
        self.lines = ["; printguard render job", "M82", "G90", "G28", "G92 E0", "M104 S210"]

    def text(self):
        return "\n".join(self.lines) + "\n"

    def travel(self, x, y, feed=6000):
        self.lines.append(f"G1 X{x:.3f} Y{y:.3f} F{feed}")
        self.x, self.y = float(x), float(y)

    def line(self, x, y):
        import math

        distance = math.hypot(x - self.x, y - self.y)
        self.e += distance * self.width * self.height / FILAMENT_AREA
        self.lines.append(f"G1 X{x:.3f} Y{y:.3f} E{self.e:.5f} F{self.feed:.0f}")
        self.x, self.y = float(x), float(y)

    def square(self, size, feed=None):
        half = size / 2.0
        self.travel(CENTER - half, CENTER - half)
        self.line(CENTER + half, CENTER - half)
        self.line(CENTER + half, CENTER + half)
        self.line(CENTER - half, CENTER + half)
        self.line(CENTER - half, CENTER - half)


def clean_job(layers=8, size=60.0):
    job = Job()
    for index in range(layers):
        job.lines.append(f"G1 Z{0.2 * (index + 1):.3f} F600")
        job.lines.append("; TYPE:Outer wall")
        job.square(size)
        job.lines.append("; TYPE:Top surface" if index == layers - 1 else "; TYPE:Internal infill")
        job.line(CENTER + size / 2.0, CENTER)
    return job.text()


def blocking_job():
    job = Job()
    job.lines.append("G1 Z0.200 F600")
    job.travel(CENTER - 20.0, CENTER)
    job.line(CENTER + 20.0, CENTER)
    job.travel(999.0, CENTER)
    return job.text()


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
# rendering helpers
# --------------------------------------------------------------------------
def _as_png_bytes(result):
    if isinstance(result, (bytes, bytearray)) and bytes(result[:8]) == PNG_SIGNATURE:
        return bytes(result)
    for name in ("png", "data", "bytes", "image"):
        value = _get(result, name, default=None)
        if isinstance(value, (bytes, bytearray)) and bytes(value[:8]) == PNG_SIGNATURE:
            return bytes(value)
    return None


def _render(fn, payload, out, **kwargs):
    """Call a renderer across the plausible signature shapes.

    ``payload`` is a single simulation or a tuple of them (heatmap vs delta).
    """
    out = Path(out)
    leading = payload if isinstance(payload, tuple) else (payload,)
    errors = []
    for args, call_kwargs in (
        ((*leading, str(out)), dict(kwargs)),
        ((*leading,), {"out_path": str(out), **kwargs}),
        ((*leading,), {"path": str(out), **kwargs}),
        ((*leading,), {"output_path": str(out), **kwargs}),
        ((*leading,), {"filename": str(out), **kwargs}),
    ):
        try:
            result = _call(fn, *args, **call_kwargs)
        except TypeError as exc:
            errors.append(exc)
            continue
        data = _as_png_bytes(result)
        if data is not None and not out.exists():
            out.write_bytes(data)
        return result
    raise AssertionError(f"could not call {getattr(fn, '__name__', fn)}: {errors[:2]}")


def _png_size(path):
    data = Path(path).read_bytes()
    assert data[:8] == PNG_SIGNATURE, f"{path} is not a PNG"
    assert data[12:16] == b"IHDR", f"{path} has no IHDR chunk"
    width, height = struct.unpack(">II", data[16:24])
    assert 0 < width <= 8192 and 0 < height <= 8192
    return width, height


# --------------------------------------------------------------------------
# PNG renderers
# --------------------------------------------------------------------------
def test_render_heatmap_png_writes_valid_png(tmp_path):
    sim = _simulate(clean_job())
    out = tmp_path / "heatmap.png"
    _render(visualize.render_heatmap_png, sim, out)

    assert out.exists() and out.stat().st_size > 8
    width, height = _png_size(out)
    assert abs(width - height) <= max(8, int(0.1 * width)), "square bed -> square map"


def test_render_delta_png_matches_heatmap_dimensions(tmp_path):
    before = _simulate(clean_job())
    after = _simulate(blocking_job())

    heat = tmp_path / "heat.png"
    delta = tmp_path / "delta.png"
    _render(visualize.render_heatmap_png, before, heat)
    _render(visualize.render_delta_png, (before, after), delta)

    heat_size = _png_size(heat)
    delta_size = _png_size(delta)
    assert delta_size == heat_size, "delta map must align 1:1 with the heatmap"


# --------------------------------------------------------------------------
# HTML inspector
# --------------------------------------------------------------------------
def _inspector(sim, out, **kwargs):
    _call(visualize.render_html_inspector, sim, str(out), **kwargs)
    assert Path(out).exists(), "render_html_inspector must write its target"
    return Path(out).read_text(encoding="utf-8", errors="replace")


def _inject_name(sim, value):
    if isinstance(sim, dict):
        clone = dict(sim)
        clone["source_name"] = value
        clone["name"] = value
        return clone
    for attr in ("source_name", "name", "title", "source"):
        try:
            setattr(sim, attr, value)
        except (AttributeError, TypeError):  # frozen dataclass or slots
            continue
    return sim


def test_render_html_inspector_is_standalone_with_canvas(tmp_path):
    sim = _simulate(clean_job())
    html = _inspector(sim, tmp_path / "inspector.html")

    assert "<canvas" in html.lower()
    assert "<script" in html.lower(), "inspector must ship its own JS"
    assert "http://" not in html and "https://" not in html, "must be standalone"


def test_render_html_inspector_embeds_animation_trace(tmp_path):
    sim = _simulate(blocking_job())
    html = _inspector(sim, tmp_path / "trace.html")

    lowered = html.lower()
    assert "animation_trace" in lowered or "frames" in lowered or "keyframes" in lowered
    assert "canvas" in lowered


def test_render_html_inspector_has_interactive_nozzy_controls(tmp_path):
    sim = _simulate(clean_job())
    html = _inspector(sim, tmp_path / "nozzy.html")

    assert "GO CRAZY" in html
    assert "Jump to Next Crash" in html


def test_render_html_inspector_escapes_injected_source_name(tmp_path):
    evil = 'evil</script><script>alert("x")</script>marker'
    sim = _inject_name(_simulate(clean_job()), evil)

    html = _inspector(sim, tmp_path / "escape.html", source_name=evil, title=evil)
    if "marker" not in html:
        html = _inspector(_inject_name(sim, evil), tmp_path / "escape2.html")

    assert "marker" in html, "source name must be rendered into the inspector"
    assert '</script><script>alert("x")</script>' not in html, "raw script injected"
    assert "<script>alert" not in html
    assert (
        "&lt;script&gt;" in html
        or "&#60;script&#62;" in html
        or "\\u003cscript" in html.lower()
        or "\\u003c/script" in html.lower()
    ), "the closing/opening tag must be escaped"


# --------------------------------------------------------------------------
# demo gallery
# --------------------------------------------------------------------------
def test_run_demo_gallery_writes_heatmaps_and_trackers(tmp_path):
    out = tmp_path / "gallery"
    out.mkdir()
    _call(visualize.run_demo_gallery, str(out))

    pngs = sorted(out.rglob("*.png"))
    htmls = sorted(out.rglob("*.html"))
    assert len(pngs) >= 2, f"expected heatmaps for each scenario, found {pngs}"
    assert len(htmls) >= 2, f"expected HTML trackers per scenario, found {htmls}"

    width, height = _png_size(pngs[0])
    assert width > 0 and height > 0

    tracker = htmls[0].read_text(encoding="utf-8", errors="replace")
    assert "<canvas" in tracker.lower()


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _cli(argv):
    try:
        result = cli.main(list(argv))
    except SystemExit as exc:
        return 0 if exc.code is None else int(exc.code)
    except TypeError:  # CLI reads sys.argv instead of an argument list
        previous = sys.argv
        sys.argv = ["printguard", *argv]
        try:
            result = cli.main()
        except SystemExit as exc:
            return 0 if exc.code is None else int(exc.code)
        finally:
            sys.argv = previous
    return 0 if result is None else int(result)


def _json_from(text):
    text = text.strip()
    starts = [index for index in (text.find("{"), text.find("[")) if index >= 0]
    assert starts, f"no JSON payload in CLI output: {text[:400]!r}"
    decoder = json.JSONDecoder()
    value, _ = decoder.raw_decode(text[min(starts):])
    return value


def _profile_names(payload):
    if isinstance(payload, list):
        return {str(item) for item in payload}
    for key in ("profiles", "items", "data", "catalog"):
        value = _get(payload, key, default=None)
        if isinstance(value, (list, dict)):
            return {str(item) for item in value}
    return set()


def test_cli_profiles_json_lists_required_printers(capsys):
    assert _cli(["profiles", "--json"]) == 0
    payload = _json_from(capsys.readouterr().out)
    assert set(REQUIRED_PROFILES) <= _profile_names(payload)


def test_cli_sim_json_reports_a_verdict(tmp_path, capsys):
    source = tmp_path / "clean.gcode"
    source.write_text(clean_job(), encoding="utf-8")

    code = _cli(["sim", str(source), "--json"])
    payload = _json_from(capsys.readouterr().out)
    assert code in (0, 1)
    verdict = _get(payload, "verdict", "status", "result", default=None)
    assert verdict is not None and str(verdict).upper() in {"PASS", "WARN", "FAIL"}


def test_cli_demo_json_writes_scenarios(tmp_path, capsys):
    out = tmp_path / "cli-demo"
    code = _cli(["demo", "--out-dir", str(out), "--json"])
    payload = _json_from(capsys.readouterr().out)

    assert code == 0
    assert payload
    assert out.exists() and any(out.rglob("*.html"))


def test_cli_gate_json_passes_clean_and_blocks_bad(tmp_path, capsys):
    clean = tmp_path / "clean.gcode"
    clean.write_text(clean_job(), encoding="utf-8")
    bad = tmp_path / "bad.gcode"
    bad.write_text(blocking_job(), encoding="utf-8")

    pass_code = _cli(["gate", str(clean), "--json"])
    pass_payload = _json_from(capsys.readouterr().out)
    assert pass_code == 0
    assert pass_payload

    block_code = _cli(["gate", str(bad), "--json"])
    block_payload = _json_from(capsys.readouterr().out)
    assert block_code == 3
    assert block_payload


def test_cli_diff_json_compares_two_jobs(tmp_path, capsys):
    first = tmp_path / "clean.gcode"
    first.write_text(clean_job(), encoding="utf-8")
    second = tmp_path / "bad.gcode"
    second.write_text(blocking_job(), encoding="utf-8")

    code = _cli(["diff", str(first), str(second), "--json"])
    payload = _json_from(capsys.readouterr().out)

    assert code in (0, 1, 3)
    assert payload
    blob = json.dumps(payload, default=str).upper()
    assert "OUT_OF_BOUNDS" in blob or "ADDED" in blob or "DIFF" in blob
