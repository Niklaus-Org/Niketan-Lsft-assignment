"""Deterministic model resolution, budget parsing, and constraint mapping."""

from __future__ import annotations

import re
from typing import Any

import slim
import tools as _tools


def parse_budget(text: str) -> float | None:
    """Parse $500k, $1M, $1,000,000, 1M, and shell-mangled ,000,000 (when $1 is eaten)."""
    patterns = [
        (r"\$\s*([\d][\d,]*(?:\.\d+)?)\s*([kKmM])?", 1, 2),
        (r"(?<![\d,])([\d][\d,]*(?:\.\d+)?)\s*([kKmM])\b", 1, 2),
        # 1,000,000 or ,000,000 (shell may eat leading digit from $1,000,000)
        (r"(?:would|deliver|at|budget)\s+\$?\s*(\d{0,2}),(\d{3}),(\d{3})\b", -1, 0),
        (r"\$\s*(\d{1,3}(?:,\d{3})+)\b", 1, 0),
        (r"(?<![\d])(\d{1,3}(?:,\d{3})+)\b", 1, 0),
    ]
    for pat, num_g, suffix_g in patterns:
        m = re.search(pat, text, re.I)
        if not m:
            continue
        if num_g == -1:
            # Comma-triple groups: (leading_digits?), 000, 000
            lead = (m.group(1) or "1").strip()
            raw = f"{lead}{m.group(2)}{m.group(3)}"
            try:
                val = float(raw)
            except ValueError:
                continue
            if val > 0:
                return val
            continue
        raw = m.group(num_g).replace(",", "")
        if not raw or not any(c.isdigit() for c in raw):
            continue
        try:
            val = float(raw)
        except ValueError:
            continue
        suffix = (m.group(suffix_g) or "").lower() if suffix_g and m.lastindex and m.lastindex >= suffix_g else ""
        if suffix == "k":
            val *= 1_000
        elif suffix == "m":
            val *= 1_000_000
        if val > 0:
            return val
    return None


def parse_budgets(text: str) -> list[float]:
    """Extract multiple budgets for compare prompts."""
    found: list[float] = []
    for m in re.finditer(r"\$\s*([\d][\d,]*(?:\.\d+)?)\s*([kKmM])?", text):
        raw = m.group(1).replace(",", "")
        if not raw:
            continue
        try:
            val = float(raw)
        except ValueError:
            continue
        suffix = (m.group(2) or "").lower()
        if suffix == "k":
            val *= 1_000
        elif suffix == "m":
            val *= 1_000_000
        if val > 0:
            found.append(val)
    # Also match bare 500k / 1M (no $) for compare prompts
    for m in re.finditer(r"(?<![\d,])([\d][\d,]*(?:\.\d+)?)\s*([kKmM])\b", text):
        raw = m.group(1).replace(",", "")
        if not raw:
            continue
        try:
            val = float(raw)
        except ValueError:
            continue
        suffix = m.group(2).lower()
        if suffix == "k":
            val *= 1_000
        elif suffix == "m":
            val *= 1_000_000
        if val > 0 and val not in found:
            found.append(val)
    return found


def extract_model_id(text: str) -> str | None:
    m = re.search(r"\bmodel\s+(\d+)\b", text, re.I)
    return m.group(1) if m else None


def wants_latest(text: str) -> bool:
    t = text.lower()
    return any(k in t for k in ("latest", "most recent", "newest"))


def wants_revenue_model(text: str) -> bool:
    return "revenue" in text.lower()


def constraint_type_from_text(text: str, metadata: dict[str, Any]) -> int | None:
    ids = metadata.get("constraint_type_ids", {})
    t = text.lower()
    for name, cid in ids.items():
        if name.lower() in t:
            return int(cid)
    return None


def _sort_models(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(models, key=lambda m: m.get("createdAt", {}).get("seconds", 0), reverse=True)


def list_success_models(kpi: str | None = None) -> list[dict[str, Any]]:
    raw = _tools.list_models()
    if raw.get("status") != "success":
        return []
    slimmed = slim.slim_models(raw["data"])
    out = [m for m in slimmed if m.get("modelStatus") == "Success"]
    if kpi:
        out = [m for m in out if m.get("outcomeKPI") == kpi]
    return _sort_models(out)


def resolve_model_id(
    model_ref: str | None,
    *,
    kpi_filter: str | None = None,
    explicit_id: str | None = None,
) -> tuple[str | None, dict[str, Any] | None]:
    """Return (model_id, model_details_slim) or (None, None) if not found."""
    if explicit_id:
        res = _tools.get_model_details(mmmRequestId=explicit_id)
        if res.get("status") != "success":
            return None, None
        full = res["data"]
        return explicit_id, {k: full[k] for k in slim.KEEP_MODEL_FIELDS if k in full}

    if model_ref == "latest":
        models = list_success_models()
        if not models:
            return None, None
        m = models[0]
        return str(m["id"]), m

    if model_ref in ("latest_revenue",):
        models = list_success_models(kpi="Revenue")
        if not models:
            return None, None
        m = models[0]
        return str(m["id"]), m

    if model_ref and model_ref.isdigit():
        return resolve_model_id(None, explicit_id=model_ref)

    return None, None


def channel_metadata() -> dict[str, Any]:
    res = _tools.channel_metadata()
    return res.get("data", {}) if res.get("status") == "success" else {}
