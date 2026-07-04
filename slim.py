"""Strip fat from tool responses before they reach the LLM or answer builder."""

from __future__ import annotations

from typing import Any

KEEP_MODEL_FIELDS = frozenset({
    "id", "modelName", "outcomeKPI", "modelStatus", "createdAt", "country", "currency",
})


def slim_models(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: m[k] for k in KEEP_MODEL_FIELDS if k in m} for m in models]


def slim_budget(data: dict[str, Any]) -> dict[str, Any]:
    return {"budgets": data.get("mmmCurrentBudgetResponseList", [])}


def slim_optimise_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    slim: list[dict[str, Any]] = []
    for r in rows:
        cur = r.get("currentBudgetData") or {}
        opt = r.get("optimisedBudgetData") or {}
        slim.append({
            "platformName": r.get("platformName"),
            "current_spend": cur.get("spend"),
            "current_revenue": cur.get("revenue"),
            "optimised_spend": opt.get("spend"),
            "optimised_revenue": opt.get("response"),
        })
    return slim


def slim_optimise(data: dict[str, Any]) -> dict[str, Any]:
    rows = (
        data.get("dateRangeToResponseMap", {})
        .get("aggregated_aggregated", {})
        .get("mmmBudgetOptimisationResponseList", [])
    )
    all_platforms = next((r for r in rows if r.get("platformName") == "All Platforms"), {})
    opt = all_platforms.get("optimisedBudgetData") or {}
    return {
        "channels": slim_optimise_rows([r for r in rows if r.get("platformName") != "All Platforms"]),
        "all_platforms_spend": opt.get("spend"),
        "all_platforms_revenue": opt.get("response"),
    }


def slim_forecast(data: dict[str, Any]) -> dict[str, Any]:
    return {"totalForecastRevenue": data.get("totalForecastRevenue")}


def slim_compare(data: dict[str, Any]) -> dict[str, Any]:
    return {"scenarios": data.get("scenarios", {})}
