"""Cost, comparison, batch, and admissibility helpers for PrintGuard.

Everything here is deterministic: no timestamps, no random values, and sorted
finding output.  Only the Python standard library is used.
"""

from __future__ import annotations

import hashlib
import inspect
from pathlib import Path

FILAMENT_AREA_MM2 = 2.405
PLA_DENSITY_G_PER_MM3 = 1.24e-3
DEFAULT_SPOOL_PRICE_PER_KG = 22.0

_PROFILE_PARAM_NAMES = {
    "profile",
    "profile_id",
    "profile_name",
    "printer_profile",
    "printer",
    "profile_key",
}
_SOURCE_PARAM_NAMES = {
    "path",
    "file",
    "filename",
    "gcode_path",
    "source",
    "model",
    "gcode",
    "loaded",
    "document",
    "data",
    "input_path",
}
_DARK_PARAM_NAMES = {"dark_filament", "dark_mode", "is_dark", "dark"}
_PATH_LIKE_NAMES = {"path", "file", "filename", "gcode_path", "input_path"}
_MODEL_LIKE_NAMES = {"model", "gcode", "loaded", "document", "data"}

_SEVERITY_MAP = {
    "info": "info",
    "note": "info",
    "ok": "info",
    "pass": "info",
    "warn": "warn",
    "warning": "warn",
    "caution": "warn",
    "medium": "warn",
    "error": "error",
    "high": "error",
    "fail": "error",
    "failed": "error",
    "critical": "critical",
    "block": "critical",
    "blocked": "critical",
    "fatal": "critical",
}
_SEVERITY_RANK = {"info": 1, "warn": 2, "error": 3, "critical": 3}
_VERDICT_RANK = {"PASS": 0, "WARN": 1, "BLOCK": 3}
_RISK_ALIASES = {
    "none": 0,
    "pass": 0,
    "ok": 0,
    "info": 1,
    "note": 1,
    "warn": 2,
    "warning": 2,
    "caution": 2,
    "error": 3,
    "block": 3,
    "blocked": 3,
    "critical": 3,
    "fail": 3,
}

_MISSING = object()


# ---------------------------------------------------------------------------
# Shared contract adapters
# ---------------------------------------------------------------------------


def _get(obj, names: tuple[str, ...], default=None):
    if isinstance(obj, dict):
        for name in names:
            if name in obj and obj[name] is not None:
                return obj[name]
        return default
    for name in names:
        if hasattr(obj, name):
            value = getattr(obj, name)
            if value is not None:
                return value
    return default


def _num(obj, names: tuple[str, ...], default=None):
    value = _get(obj, names, None)
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _normalise_verdict(value) -> str:
    if not isinstance(value, str) or not value.strip():
        return ""
    upper = value.strip().upper()
    if upper in ("OK", "CLEAN", "GOOD", "PASSED", "PASS"):
        return "PASS"
    if upper in ("WARNING", "CAUTION", "WARN"):
        return "WARN"
    if upper in (
        "FAIL",
        "FAILED",
        "BLOCKED",
        "BLOCK",
        "ERROR",
        "CRITICAL",
        "FATAL",
    ):
        return "BLOCK"
    return upper


def _findings(result) -> list:
    value = _get(
        result,
        ("findings", "issues", "problems", "violations", "warnings"),
        [],
    )
    if value is None:
        return []
    if isinstance(value, dict):
        return list(value.values())
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=repr)
    return [value]


def _verdict(result) -> str:
    explicit = _normalise_verdict(
        _get(result, ("verdict", "status", "decision", "result"), None)
    )
    if explicit:
        return explicit
    findings = _findings(result)
    severe = 0
    warnings = 0
    for finding in findings:
        raw = str(
            _get(finding, ("severity", "risk", "level", "kind", "type"), "warn")
        ).lower()
        if _SEVERITY_MAP.get(raw, "warn") in ("error", "critical"):
            severe += 1
        else:
            warnings += 1
    if severe:
        return "BLOCK"
    if warnings:
        return "WARN"
    return "PASS"


def _normalise_finding(finding) -> dict:
    raw_severity = str(
        _get(finding, ("severity", "risk", "level", "kind", "type"), "warn")
    ).lower()
    severity = _SEVERITY_MAP.get(raw_severity, "warn")

    code = _get(finding, ("code", "id", "rule", "type", "kind"), "")
    code = str(code).strip() if code is not None else ""

    message = _get(
        finding, ("message", "detail", "description", "msg", "text"), ""
    )
    if not message:
        if isinstance(finding, dict):
            message = str(sorted((str(k), str(v)) for k, v in finding.items()))
        else:
            message = type(finding).__name__
    message = str(message).strip()

    return {
        "code": code or "finding",
        "severity": severity,
        "message": message,
    }


def _normalised_findings(result) -> list[dict]:
    normalised = [_normalise_finding(item) for item in _findings(result)]
    normalised.sort(
        key=lambda item: (
            -_SEVERITY_RANK.get(item["severity"], 2),
            item["code"],
            item["message"],
        )
    )
    return normalised


def _preferred_source_form(simulate) -> str:
    try:
        parameters = list(inspect.signature(simulate).parameters.values())
    except (TypeError, ValueError):
        return "loaded"
    if not parameters:
        return "loaded"
    lowered = parameters[0].name.lower()
    if lowered in _PATH_LIKE_NAMES:
        return "path"
    if lowered in _MODEL_LIKE_NAMES:
        return "loaded"
    return "loaded"


def _invoke_simulate(fn, source, profile_id: str, dark_filament=None):
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(source, profile_id)

    args: list = []
    kwargs: dict = {}
    positional_index = 0

    for parameter in signature.parameters.values():
        name = parameter.name.lower()
        if parameter.kind is parameter.VAR_POSITIONAL:
            break
        if parameter.kind is parameter.VAR_KEYWORD:
            continue

        if parameter.kind is parameter.POSITIONAL_ONLY:
            if positional_index == 0:
                args.append(source)
            elif name in _PROFILE_PARAM_NAMES:
                args.append(profile_id)
            positional_index += 1
            continue

        if name in _PROFILE_PARAM_NAMES:
            kwargs[parameter.name] = profile_id
            continue
        if name in _DARK_PARAM_NAMES:
            if dark_filament is not None:
                kwargs[parameter.name] = bool(dark_filament)
            continue
        if parameter.kind is parameter.KEYWORD_ONLY and name in _SOURCE_PARAM_NAMES:
            kwargs[parameter.name] = source
            continue
        if (
            positional_index == 0
            and parameter.kind is parameter.POSITIONAL_OR_KEYWORD
        ):
            args.append(source)
            positional_index += 1

    return fn(*args, **kwargs)


def _simulate(path, profile_id: str, dark_filament=None):
    """Call the shared simulator contract, accepting files, text, or results."""
    if hasattr(path, "findings") and (
        hasattr(path, "verdict") or hasattr(path, "estimated_time_s")
    ):
        return path
    from .simulator import simulate

    model = None
    try:
        from .parser import load_gcode_or_3mf
    except (ImportError, AttributeError):
        load_gcode_or_3mf = None

    if load_gcode_or_3mf is not None:
        try:
            model = load_gcode_or_3mf(path if isinstance(path, Path) else str(path))
        except TypeError:
            model = load_gcode_or_3mf(Path(str(path)))
        except (ImportError, AttributeError, NotImplementedError):
            model = None

    raw_src = path if isinstance(path, Path) else str(path)
    if _preferred_source_form(simulate) == "path":
        candidates = [raw_src, model]
    else:
        candidates = [model, raw_src]

    last_error: Exception | None = None
    for candidate in candidates:
        if candidate is None:
            continue
        try:
            return _invoke_simulate(
                simulate, candidate, profile_id, dark_filament
            )
        except (TypeError, AttributeError) as error:
            last_error = error
            continue

    if last_error is not None:
        raise last_error
    return _invoke_simulate(simulate, raw_src, profile_id, dark_filament)


def _time_s(result) -> float:
    value = _num(
        result,
        (
            "time_s",
            "print_time_s",
            "estimated_time_s",
            "duration_s",
            "time_sec",
            "estimated_time_sec",
            "print_time",
        ),
        None,
    )
    if value is not None:
        return value
    minutes = _num(
        result,
        ("time_min", "print_time_min", "duration_min", "estimated_time_min"),
        None,
    )
    if minutes is not None:
        return minutes * 60.0
    hours = _num(
        result,
        ("time_h", "print_time_h", "duration_h", "estimated_time_h"),
        None,
    )
    if hours is not None:
        return hours * 3600.0
    return 0.0


def _filaments(result) -> tuple[float, float]:
    stats = _get(result, ("stats",), None)
    purge = _num(
        result,
        ("purge_g", "purge_filament_g", "flush_g", "purge_grams"),
        None,
    )
    if purge is None:
        purge_mm3 = _num(
            result,
            (
                "purge_mm3",
                "purge_volume_mm3",
                "flush_mm3",
                "purge_volume",
            ),
            None,
        )
        if purge_mm3 is None and stats is not None:
            purge_mm3 = _num(
                stats,
                ("purge_mm3", "purge_volume_mm3", "flush_mm3", "purge_volume"),
                None,
            )
        purge = (
            purge_mm3 * PLA_DENSITY_G_PER_MM3
            if purge_mm3 is not None
            else 0.0
        )

    total = _num(
        result,
        (
            "total_filament_g",
            "filament_g",
            "filament_used_g",
            "total_g",
            "filament_grams",
        ),
        None,
    )
    part = _num(
        result,
        (
            "part_g",
            "part_filament_g",
            "model_filament_g",
            "extruded_g",
            "model_g",
            "part_grams",
        ),
        None,
    )
    if part is None and stats is not None:
        part_mm3 = _num(stats, ("extruded_mm3", "model_mm3", "part_mm3"), None)
        if part_mm3 is not None:
            part = part_mm3 * PLA_DENSITY_G_PER_MM3
        else:
            fil_mm = _num(stats, ("filament_mm", "extruded_mm"), None)
            if fil_mm is not None:
                part = fil_mm * FILAMENT_AREA_MM2 * PLA_DENSITY_G_PER_MM3

    if part is None:
        part = max(0.0, total - purge) if total is not None else 0.0
    if total is None:
        total = part + purge
    if total + 1e-9 < part + purge:
        total = part + purge

    return max(0.0, part), max(0.0, purge)


def estimate_cost(
    sim, *, spool_price_per_kg: float = DEFAULT_SPOOL_PRICE_PER_KG
) -> dict:
    """Estimate part, purge, and total filament cost from one simulation."""
    if isinstance(sim, (str, Path)) or (
        not hasattr(sim, "findings") and not isinstance(sim, dict)
    ):
        sim = _simulate(sim, "bambu_p2s")
    part_g, purge_g = _filaments(sim)
    total_g = part_g + purge_g
    price_per_g = max(0.0, float(spool_price_per_kg)) / 1000.0

    return {
        "part_g": round(part_g, 4),
        "purge_g": round(purge_g, 4),
        "total_g": round(total_g, 4),
        "part_cost_usd": round(part_g * price_per_g, 6),
        "purge_cost_usd": round(purge_g * price_per_g, 6),
        "total_cost_usd": round(total_g * price_per_g, 6),
        "purge_pct": round(
            (purge_g / total_g * 100.0) if total_g > 0 else 0.0, 4
        ),
    }


def _render_delta(sim_a, sim_b, path_a, path_b, output_path):
    from .visualize import render_delta_png

    try:
        signature = inspect.signature(render_delta_png)
    except (TypeError, ValueError):
        return render_delta_png(sim_a, sim_b, str(output_path))

    a_names = {"sim_a", "a", "before", "old", "sim1", "left", "first"}
    b_names = {"sim_b", "b", "after", "new", "sim2", "right", "second"}
    a_path_names = {"path_a", "file_a", "gcode_a", "input_a"}
    b_path_names = {"path_b", "file_b", "gcode_b", "input_b"}
    out_names = {
        "out",
        "output",
        "output_path",
        "png_path",
        "delta_png_path",
        "destination",
        "target",
        "out_path",
    }

    args: list = []
    kwargs: dict = {}
    for parameter in signature.parameters.values():
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            continue
        name = parameter.name.lower()
        value = _MISSING
        if name in a_names:
            value = sim_a
        elif name in b_names:
            value = sim_b
        elif name in a_path_names:
            value = str(path_a)
        elif name in b_path_names:
            value = str(path_b)
        elif name in out_names:
            value = str(output_path)

        if value is _MISSING:
            continue
        if parameter.kind is parameter.POSITIONAL_ONLY:
            args.append(value)
        else:
            kwargs[parameter.name] = value

    try:
        return render_delta_png(*args, **kwargs)
    except TypeError:
        return render_delta_png(sim_a, sim_b, str(output_path))


def diff_simulations(
    path_a: str | Path,
    path_b: str | Path,
    *,
    profile: str = "bambu_p2s",
    delta_png_path: str | Path | None = None,
) -> dict:
    """Compare two sliced files (or SimulationResult objects) and report deltas."""
    sim_a = _simulate(path_a, profile)
    sim_b = _simulate(path_b, profile)

    cost_a = estimate_cost(sim_a)
    cost_b = estimate_cost(sim_b)

    findings_a = _normalised_findings(sim_a)
    findings_b = _normalised_findings(sim_b)
    keys_a = {(item["code"], item["message"]) for item in findings_a}
    keys_b = {(item["code"], item["message"]) for item in findings_b}

    resolved = [
        item
        for item in findings_a
        if (item["code"], item["message"]) not in keys_b
    ]
    new = [
        item
        for item in findings_b
        if (item["code"], item["message"]) not in keys_a
    ]

    if delta_png_path is not None:
        _render_delta(sim_a, sim_b, Path(path_a), Path(path_b), delta_png_path)

    return {
        "delta_time_s": round(_time_s(sim_b) - _time_s(sim_a), 6),
        "delta_filament_g": round(
            cost_b["total_g"] - cost_a["total_g"], 6
        ),
        "delta_purge_g": round(cost_b["purge_g"] - cost_a["purge_g"], 6),
        "delta_cost_usd": round(
            cost_b["total_cost_usd"] - cost_a["total_cost_usd"], 6
        ),
        "verdict_a": _verdict(sim_a),
        "verdict_b": _verdict(sim_b),
        "resolved_findings": resolved,
        "new_findings": new,
    }


def batch_simulate(
    paths: list[str | Path],
    *,
    profile: str = "bambu_p2s",
    dark_filament: bool = False,
) -> dict:
    """Simulate several plates and aggregate time, filament, and verdicts."""
    files: list[dict] = []
    total_time = 0.0
    total_filament = 0.0
    total_purge = 0.0
    total_cost = 0.0
    counts = {"PASS": 0, "WARN": 0, "BLOCK": 0, "ERROR": 0}

    for path in paths:
        is_raw = (
            hasattr(path, "findings")
            or (isinstance(path, str) and ("\n" in path or len(path) > 512))
        )
        source = path if is_raw else Path(path)
        entry = {"path": "<memory>" if is_raw else str(source)}
        try:
            sim = _simulate(source, profile, dark_filament)
            cost = estimate_cost(sim)
            verdict = _verdict(sim)
            if verdict not in counts:
                verdict = "WARN"
            findings = _normalised_findings(sim)
            entry.update(
                {
                    "ok": verdict == "PASS",
                    "verdict": verdict,
                    "time_s": round(_time_s(sim), 6),
                    "filament_g": cost["total_g"],
                    "purge_g": cost["purge_g"],
                    "cost_usd": cost["total_cost_usd"],
                    "finding_count": len(findings),
                    "error": None,
                }
            )
            counts[verdict] += 1
            total_time += entry["time_s"]
            total_filament += entry["filament_g"]
            total_purge += entry["purge_g"]
            total_cost += entry["cost_usd"]
        except Exception as error:  # noqa: BLE001 - reported per file
            counts["ERROR"] += 1
            entry.update(
                {
                    "ok": False,
                    "verdict": "ERROR",
                    "time_s": 0.0,
                    "filament_g": 0.0,
                    "purge_g": 0.0,
                    "cost_usd": 0.0,
                    "finding_count": 0,
                    "error": f"{type(error).__name__}: {error}",
                }
            )
        files.append(entry)

    total = len(files)
    passed = counts["PASS"]
    summary = {
        "passed": passed,
        "failed": total - passed,
        "warned": counts["WARN"],
        "blocked": counts["BLOCK"],
        "errors": counts["ERROR"],
        "total": total,
    }

    return {
        "profile": profile,
        "dark_filament": bool(dark_filament),
        "files": files,
        "totals": {
            "count": total,
            "time_s": round(total_time, 6),
            "filament_g": round(total_filament, 4),
            "purge_g": round(total_purge, 4),
            "cost_usd": round(total_cost, 6),
        },
        "summary": summary,
        "ok": counts["BLOCK"] == 0 and counts["ERROR"] == 0,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _counts(findings: list[dict]) -> dict[str, int]:
    counts = {"info": 0, "warn": 0, "error": 0, "critical": 0, "total": 0}
    for finding in findings:
        severity = finding["severity"]
        counts[severity] = counts.get(severity, 0) + 1
        counts["total"] += 1
    return counts


def _gate_receipt(
    *,
    sha: str,
    profile: str,
    max_risk: str,
    decision: str,
    exit_code: int,
    findings: list[dict],
    summary: str,
) -> dict:
    counts = _counts(findings)
    return {
        "schema": "printguard/gate/v1",
        "ok": decision != "BLOCK",
        "decision": decision,
        "exit_code": exit_code,
        "input_sha256": sha,
        "profile_id": profile,
        "max_risk": max_risk,
        "finding_counts": counts,
        "summary": summary,
        "findings": findings,
    }


def admissibility_gate(
    path: str | Path,
    *,
    profile: str = "bambu_p2s",
    max_risk: str = "warn",
    dark_filament: bool = False,
) -> dict:
    """Return a deterministic admissibility receipt for one sliced file.

    Exit codes: ``0`` pass/warn (within the permitted risk), ``3`` blocked,
    ``2`` error (unreadable input, simulator failure, bad argument).
    """
    is_raw = (
        hasattr(path, "findings")
        or (isinstance(path, str) and ("\n" in path or len(path) > 512))
    )
    source = path if is_raw else Path(path)
    if isinstance(source, Path):
        try:
            sha = _sha256(source)
        except OSError:
            sha = ""
    elif isinstance(source, str):
        sha = hashlib.sha256(source.encode("utf-8", "replace")).hexdigest()
    else:
        sha = hashlib.sha256(repr(source).encode("utf-8", "replace")).hexdigest()

    risk_name = str(max_risk).strip().lower()
    ceiling = _RISK_ALIASES.get(risk_name)
    if ceiling is None:
        finding = {
            "code": "invalid_max_risk",
            "severity": "critical",
            "message": f"unsupported max_risk value {max_risk!r}",
        }
        return _gate_receipt(
            sha=sha,
            profile=profile,
            max_risk=risk_name,
            decision="BLOCK",
            exit_code=2,
            findings=[finding],
            summary=f"invalid max_risk {max_risk!r}",
        )

    try:
        sim = _simulate(source, profile, dark_filament)
    except Exception as error:  # noqa: BLE001 - receipt must be deterministic
        finding = {
            "code": "simulation_error",
            "severity": "critical",
            "message": f"{type(error).__name__}: {error}",
        }
        return _gate_receipt(
            sha=sha,
            profile=profile,
            max_risk=risk_name,
            decision="BLOCK",
            exit_code=2,
            findings=[finding],
            summary="simulation error",
        )

    findings = _normalised_findings(sim)
    verdict = _verdict(sim)
    level = _VERDICT_RANK.get(verdict, 1)
    for finding in findings:
        level = max(level, _SEVERITY_RANK.get(finding["severity"], 2))

    if verdict == "BLOCK" or level > ceiling:
        decision = "BLOCK"
        exit_code = 3
        summary = (
            f"verdict {verdict.lower()}; "
            f"{len(findings)} finding(s) above permitted risk {risk_name!r}"
        )
    elif level > 0:
        decision = "WARN"
        exit_code = 0
        summary = (
            f"verdict {verdict.lower()}; {len(findings)} finding(s) within "
            f"permitted risk {risk_name!r}"
        )
    else:
        decision = "PASS"
        exit_code = 0
        summary = f"verdict {verdict.lower()}; no findings"

    return _gate_receipt(
        sha=sha,
        profile=profile,
        max_risk=risk_name,
        decision=decision,
        exit_code=exit_code,
        findings=findings,
        summary=summary,
    )
