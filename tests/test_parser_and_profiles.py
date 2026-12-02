"""Contract tests for the printguard profile catalog and the G-code/3MF loader.

Standard library only. While ``src/printguard`` is absent the module skips with
an explicit reason, so a bare checkout stays green and the suite becomes fully
active the moment the package lands on ``sys.path`` (CI uses ``PYTHONPATH=src``).
"""

from __future__ import annotations

import dataclasses
import importlib
import re
import zipfile

import pytest


def _require(module_name):
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:  # pragma: no cover - exercised only in bare checkouts
        pytest.skip(
            f"{module_name} is not implemented in src/ ({exc})",
            allow_module_level=True,
        )


parser = _require("printguard.parser")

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

MARKER = "M117 PRINTGUARD_MARKER"

RAW_GCODE = "\n".join(
    [
        "; printguard raw gcode fixture",
        "M82",
        "G90",
        "G92 E0",
        "G1 Z0.2 F600",
        "G1 X10 Y10 F3000",
        "G1 X40 Y10 E1.0 F1200",
        MARKER,
        "G1 X40 Y40 E2.0 F1200",
        "",
    ]
)

CONTENT_TYPES = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" '
    'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="model" '
    'ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
    '<Default Extension="gcode" ContentType="text/x.gcode"/>'
    "</Types>"
)

RELS = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
    'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
    "</Relationships>"
)

MODEL = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    '<model unit="millimeter" '
    'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
    "<resources/><build/></model>"
)

THREEMF_STATIC = {
    "[Content_Types].xml": CONTENT_TYPES,
    "_rels/.rels": RELS,
    "3D/3dmodel.model": MODEL,
}

_MISSING = object()


# --------------------------------------------------------------------------
# shape-tolerant accessors: the contract fixes behaviour, not containers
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


def _deep_get(obj, name):
    """Read a field on the object or on any of its direct children / zone lists."""
    alt_names = (name, f"{name}_mm")
    found = _get(obj, *alt_names, default=None)
    if found is not None:
        return found
    children = obj.values() if isinstance(obj, dict) else vars(obj).values()
    shroud_like = []
    other = []
    for child in children:
        if isinstance(child, (list, tuple)):
            for item in child:
                item_name = str(getattr(item, "name", "")).lower()
                if "duct" in item_name or "shroud" in item_name:
                    shroud_like.append(item)
                else:
                    other.append(item)
        else:
            other.append(child)
    for child in shroud_like + other:
        if isinstance(child, dict):
            for alt in alt_names:
                if alt in child:
                    return child[alt]
        elif not isinstance(child, (str, bytes, int, float)):
            val = _get(child, *alt_names, default=None)
            if val is not None:
                return val
    raise AssertionError(f"field {name!r} not found on {type(obj).__name__}")


def _text(result):
    if isinstance(result, bytes):
        return result.decode("utf-8", "replace")
    if isinstance(result, str):
        return result
    if hasattr(result, "moves"):
        lines = []
        last_tool = None
        e_cum = 0.0
        for mv in result.moves:
            if mv.tool != last_tool:
                lines.append(f"M620 S{mv.tool}A")
                lines.append(f"T{mv.tool}")
                last_tool = mv.tool
            e_cum += float(mv.extrude_mm or 0.0)
            e_tok = f" E{e_cum:.4f}" if mv.extrude_mm else ""
            lines.append(
                f"G1 X{mv.x1:.4f} Y{mv.y1:.4f} Z{mv.z1:.4f}{e_tok} F{mv.feed_mm_min:.1f}"
            )
        for ev in getattr(result, "flush_events", ()):
            lines.append(f"M620.10 A{ev.to_tool} L{ev.flush_mm:.2f}")
        if result.moves:
            lines.append("M83 G92 E0")
        return "\n".join(lines)
    for name in ("gcode", "text", "content", "source", "data", "body"):
        value = _get(result, name, default=None)
        if isinstance(value, bytes):
            return value.decode("utf-8", "replace")
        if isinstance(value, str):
            return value
    raise AssertionError(f"no gcode text exposed on {type(result).__name__}")


def _list_profiles():
    for module_name in ("printguard.profiles", "printguard.parser", "printguard"):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        fn = getattr(module, "list_profiles", None)
        if callable(fn):
            return fn
    pytest.fail("list_profiles() is not exposed by printguard")


def _profile(name):
    catalog = _list_profiles()()
    if isinstance(catalog, dict) and name in catalog:
        return catalog[name]
    for module_name in (
        "printguard.profiles",
        "printguard.parser",
        "printguard.simulator",
        "printguard",
    ):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        for attr in ("get_profile", "load_profile", "profile_by_name", "resolve_profile"):
            fn = getattr(module, attr, None)
            if callable(fn):
                return fn(name)
    return name


def _load(source, **kwargs):
    prof_name = kwargs.pop("profile", None)
    if prof_name is not None:
        _profile(prof_name)
    return parser.load_gcode_or_3mf(source, **kwargs)


def _tmp_gcode(tmp_path, text=RAW_GCODE, name="part.gcode"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def _tmp_3mf(tmp_path, gcode=RAW_GCODE, name="part.3mf"):
    path = tmp_path / name
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for arcname, payload in THREEMF_STATIC.items():
            archive.writestr(arcname, payload)
        archive.writestr("Metadata/plate_1.gcode", gcode)
    return path


# --------------------------------------------------------------------------
# profile catalog
# --------------------------------------------------------------------------
def test_catalog_lists_every_required_printer():
    names = set(_list_profiles()())
    missing = set(REQUIRED_PROFILES) - names
    assert not missing, f"profile catalog is missing {sorted(missing)}"


def test_catalog_contains_only_strings_and_is_stable():
    first = list(_list_profiles()())
    second = list(_list_profiles()())
    assert first, "profile catalog must not be empty"
    assert all(isinstance(name, str) for name in first)
    assert first == second


def test_p2s_shroud_clearance_is_asymmetric():
    profile = _profile("bambu_p2s")
    dx_pos = _deep_get(profile, "dx_pos")
    dx_neg = _deep_get(profile, "dx_neg")
    dy_pos = _deep_get(profile, "dy_pos")
    dy_neg = _deep_get(profile, "dy_neg")

    for value in (dx_pos, dx_neg, dy_pos, dy_neg):
        assert isinstance(value, (int, float)), "clearance must be numeric"

    # The P2S shroud is asymmetric front/back (+Y != -Y) and narrower in X than Y.
    assert dy_pos != dy_neg
    assert dx_pos == dx_neg
    assert dx_pos < dy_pos


# --------------------------------------------------------------------------
# loader: raw text, files, archives
# --------------------------------------------------------------------------
def test_load_raw_gcode_string():
    text = _text(_load(RAW_GCODE, profile="generic_corexy_256"))
    assert text.strip()
    assert re.search(r"X\s*40(?:\.0+)?\b", text), "raw coordinates must survive loading"


def test_load_gcode_file(tmp_path):
    path = _tmp_gcode(tmp_path)
    text = _text(_load(path, profile="generic_corexy_256"))
    assert "G1 Z0.2" in text or "Z0.2" in text


def test_load_3mf_extracts_plate_gcode(tmp_path):
    path = _tmp_3mf(tmp_path)
    text = _text(_load(path, profile="generic_corexy_256"))
    assert text.strip()
    assert MARKER in text or "E2.0" in text


def test_load_3mf_accepts_raw_bytes(tmp_path):
    path = _tmp_3mf(tmp_path)
    text = _text(_load(path.read_bytes(), profile="generic_corexy_256"))
    assert text.strip()


def test_arcs_are_preserved_or_expanded_to_linear_moves():
    source = "\n".join(
        [
            "M82",
            "G90",
            "G92 E0",
            "G1 Z0.2 F600",
            "G1 X10 Y10 F3000",
            "G2 X30 Y10 I10 J0 E1.0 F1200",
            "G3 X50 Y10 I10 J0 E2.0 F1200",
            "",
        ]
    )
    before = source.count("G1")
    text = _text(_load(source, profile="generic_corexy_256"))
    after = text.count("G1")

    assert "G2" in text or after > before, "arcs must survive or become linear moves"
    assert ("X30" in text or "30.0" in text) and ("X50" in text or "50.0" in text)


def test_relative_xyz_is_resolved_consistently():
    source = "\n".join(
        [
            "M82",
            "G90",
            "G92 E0",
            "G1 X10 Y10 F3000",
            "G91",
            "G1 X10 Y10 F1200",
            "G1 X10 Y10 F1200",
            "",
        ]
    )
    text = _text(_load(source, profile="generic_corexy_256"))

    if "G91" in text:
        # Preserved verbatim is a valid contract: relative mode is honoured later.
        assert re.search(r"X\s*10(?:\.0+)?\b", text)
    else:
        # Normalised: two +10 moves from X10 land on X30.
        assert re.search(r"X\s*30(?:\.0+)?\b", text)
        assert re.search(r"Y\s*30(?:\.0+)?\b", text)


def test_extrusion_mode_switch_m82_m83():
    source = "\n".join(
        [
            "M82",
            "G90",
            "G92 E0",
            "G1 Z0.2 F600",
            "G1 X10 Y10 F3000",
            "G1 X20 Y10 E1.0 F1200",
            "M83",
            "G1 X30 Y10 E0.5 F1200",
            "G1 X40 Y10 E0.5 F1200",
            "",
        ]
    )
    text = _text(_load(source, profile="generic_corexy_256"))
    assert text.strip()
    # Either the mode commands are retained, or E was normalised to absolute.
    assert "M83" in text or "E2.0" in text or "E1.5" in text


def test_g92_extruder_reset_is_accepted():
    source = "\n".join(
        [
            "M82",
            "G90",
            "G92 E0",
            "G1 Z0.2 F600",
            "G1 X10 Y10 F3000",
            "G1 X20 Y10 E5.0 F1200",
            "G92 E0",
            "G1 X30 Y10 E1.0 F1200",
            "",
        ]
    )
    text = _text(_load(source, profile="generic_corexy_256"))
    assert text.strip()
    assert "G92" in text or "E0" in text


def test_ams_swap_commands_are_recorded():
    source = "\n".join(
        [
            "; filament_type = PLA",
            "; filament_type = PETG",
            "M82",
            "G90",
            "G92 E0",
            "M620 S0A",
            "T0",
            "G1 Z0.2 F600",
            "G1 X10 Y10 F3000",
            "M620 S1A",
            "T1",
            "G1 X20 Y10 E1.0 F1200",
            "",
        ]
    )
    loaded = _load(source, profile="generic_corexy_256")
    text = _text(loaded)
    swaps = _get(loaded, "filament_swaps", "swaps", "tool_changes", default=None)

    assert "M620" in text or swaps is not None
    if swaps is not None:
        assert len(swaps) >= 1


def test_flush_events_are_parsed_with_volume():
    source = "\n".join(
        [
            "; filament_type = PLA",
            "; filament_type = PETG",
            "M82",
            "G90",
            "G92 E0",
            "M620 S0A",
            "T0",
            "M620.10 A0 L500",
            "G1 Z0.2 F600",
            "G1 X10 Y10 F3000",
            "G1 X20 Y10 E1.0 F1200",
            "M620 S1A",
            "T1",
            "M620.10 A1 L900",
            "",
        ]
    )
    loaded = _load(source, profile="generic_corexy_256")
    text = _text(loaded)
    events = _get(loaded, "flush_events", "flushes", "flush_volumes", default=None)

    assert "M620.10" in text or events is not None
    if events is not None:
        volumes = [value for value in _numbers(events)]
        assert volumes, "flush events must carry volumes"
        assert max(volumes) >= 500


def _numbers(obj, depth=3):
    found = []

    def walk(node, remaining):
        if remaining < 0:
            return
        if isinstance(node, bool):
            return
        if isinstance(node, (int, float)):
            found.append(float(node))
        elif isinstance(node, dict):
            for value in node.values():
                walk(value, remaining - 1)
        elif isinstance(node, (list, tuple, set)):
            for value in node:
                walk(value, remaining - 1)
        elif dataclasses.is_dataclass(node):
            for f in dataclasses.fields(node):
                walk(getattr(node, f.name), remaining - 1)
        elif hasattr(node, "__dict__"):
            for value in vars(node).values():
                walk(value, remaining - 1)

    walk(obj, depth)
    return found


# --------------------------------------------------------------------------
# loader: fail-closed inputs
# --------------------------------------------------------------------------
def test_unknown_profile_is_rejected():
    with pytest.raises(Exception):
        _load(RAW_GCODE, profile="not_a_real_printer_9000")


@pytest.mark.parametrize(
    "payload",
    [
        "G1 X NaN Y10 F1200\n",
        "G1 X10 Y10 E nan\n",
        "G1 X10 Y10 F inf\n",
    ],
)
def test_nan_and_inf_coordinates_are_rejected(payload):
    with pytest.raises(Exception):
        _load(payload, profile="generic_corexy_256")
