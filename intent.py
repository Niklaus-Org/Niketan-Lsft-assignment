"""Rule-based intent classification (0 LLM hops) + optional OpenAI narration."""

from __future__ import annotations

import json
import re
from typing import Any

import resolver
from config import get_openai_api_key, use_openai_narration


def classify_intent(prompt: str) -> dict[str, Any]:
    """Deterministic intent parser covering all 12 golden prompts."""
    p = prompt.lower().strip()
    explicit_id = resolver.extract_model_id(prompt)
    budget = resolver.parse_budget(prompt)
    budgets = resolver.parse_budgets(prompt)

    if re.match(r"^list my models\.?$", p) or ("list" in p and "model" in p and "optimis" not in p):
        return {"intent": "list"}

    if "locked" in p and "channel" in p:
        return {
            "intent": "locked_channels",
            "model_ref": "explicit" if explicit_id else "latest",
            "explicit_id": explicit_id,
        }

    if "conversion" in p:
        return {
            "intent": "conversions_check",
            "model_ref": "latest_revenue" if resolver.wants_revenue_model(prompt) else "latest",
        }

    if ("hit" in p or "need" in p) and "budget" in p and ("revenue" in p or "$" in prompt):
        return {
            "intent": "target_kpi",
            "model_ref": "latest",
            "target_revenue": resolver.parse_budget(prompt),
        }

    if "compare" in p and len(budgets) >= 2:
        return {
            "intent": "compare",
            "model_ref": "latest",
            "budgets": budgets,
        }

    if "current budget" in p or ("get" in p and "budget" in p and "latest" in p):
        return {
            "intent": "current_budget",
            "model_ref": "latest" if resolver.wants_latest(prompt) else "explicit",
            "explicit_id": explicit_id,
        }

    if re.match(r"^optimis[e]?\s+my\s+budget\.?$", p):
        return {"intent": "optimise_vague"}

    if "optimis" in p:
        has_forecast = "forecast" in p
        intent = "forecast_chain" if has_forecast else "optimise"
        model_ref = "latest_revenue" if resolver.wants_revenue_model(prompt) else "latest"
        if explicit_id:
            model_ref = "explicit"
        return {
            "intent": intent,
            "model_ref": model_ref,
            "explicit_id": explicit_id,
            "budget": budget,
            "constraint": _constraint_word(prompt),
        }

    if "forecast" in p or "revenue would" in p or ("revenue" in p and "deliver" in p and "model" in p):
        return {
            "intent": "forecast",
            "model_ref": "explicit" if explicit_id else "latest",
            "explicit_id": explicit_id,
            "budget": budget,
        }

    return {"intent": "unknown"}


def _constraint_word(prompt: str) -> str | None:
    t = prompt.lower()
    for word in ("aggressive", "moderate", "conservative", "current"):
        if word in t:
            return word
    return None


def _slim_for_llm(intent: str, slim_data: dict[str, Any]) -> dict[str, Any]:
    """Further reduce payload sent to OpenAI (never send 220 models)."""
    if intent == "list":
        models = slim_data.get("models", [])
        return {"count": slim_data.get("count", len(models)), "newest_10": models[:10]}
    return slim_data


def narrate_with_openai(prompt: str, slim_data: dict[str, Any], intent: str) -> tuple[str, int, int, int]:
    """Optional OpenAI narration. Returns (answer, llm_calls, prompt_tokens, completion_tokens)."""
    if not use_openai_narration():
        return format_answer(intent, slim_data), 0, 0, 0

    api_key = get_openai_api_key()
    if not api_key:
        return format_answer(intent, slim_data), 0, 0, 0

    try:
        from langchain_openai import ChatOpenAI
        from langchain_core.messages import HumanMessage, SystemMessage

        llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0,
            api_key=api_key,
            timeout=20,
            max_retries=1,
        )
        system = (
            "You are a marketing budget assistant. Write a concise, grounded answer using "
            "ONLY the JSON data provided. Never invent numbers or fields not in the data."
        )
        user = json.dumps(
            {"user_prompt": prompt, "intent": intent, "tool_results": _slim_for_llm(intent, slim_data)},
            default=str,
        )
        resp = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
        pt = getattr(resp, "response_metadata", {}).get("token_usage", {}).get("prompt_tokens", 0)
        ct = getattr(resp, "response_metadata", {}).get("token_usage", {}).get("completion_tokens", 0)
        if not pt and hasattr(resp, "usage_metadata") and resp.usage_metadata:
            pt = resp.usage_metadata.get("input_tokens", 0)
            ct = resp.usage_metadata.get("output_tokens", 0)
        return resp.content.strip(), 1, int(pt or 0), int(ct or 0)
    except Exception:
        return format_answer(intent, slim_data), 0, 0, 0


def format_answer(intent: str, data: dict[str, Any]) -> str:
    """Template fallback — always grounded in slim tool data."""
    if intent == "list":
        models = data.get("models", [])
        lines = [f"You have {data.get('count', len(models))} models. Newest first:"]
        for m in models[:10]:
            lines.append(
                f"- {m.get('modelName')} (id={m.get('id')}, KPI={m.get('outcomeKPI')}, "
                f"status={m.get('modelStatus')}, country={m.get('country')})"
            )
        if len(models) > 10:
            lines.append(f"... and {len(models) - 10} more.")
        return "\n".join(lines)

    if intent in ("optimise", "forecast_chain"):
        return (
            f"Optimised model {data.get('model_id')} with budget ${data.get('budget', 0):,.0f} "
            f"({data.get('constraint_name', 'default')} constraints). "
            f"Optimised revenue: ${data.get('all_platforms_revenue', 0):,.2f}."
            + (
                f" Forecast revenue: ${data.get('totalForecastRevenue', 0):,.2f}."
                if data.get("totalForecastRevenue") is not None
                else ""
            )
        )

    if intent == "forecast":
        return (
            f"For model {data.get('model_id')} with budget ${data.get('budget', 0):,.0f}, "
            f"forecast revenue is ${data.get('totalForecastRevenue', 0):,.2f}."
        )

    if intent == "current_budget":
        budgets = data.get("budgets", [])
        parts = [f"Current budget for model {data.get('model_id')}:"]
        for b in budgets:
            parts.append(f"- {b.get('timePeriod')}: ${b.get('budget', 0):,}")
        return "\n".join(parts)

    if intent == "locked_channels":
        locked = data.get("locked_channels", [])
        period = data.get("time_period", "quarter")
        budget = data.get("total_budget")
        basis = (
            f" (quarterly current budget ${budget:,.0f} from tools, "
            f"locked = currentBudgetData.spend == 0 per channel_metadata)"
            if budget is not None
            else " (locked = currentBudgetData.spend == 0 per channel_metadata)"
        )
        if locked:
            return (
                f"Locked channels for model {data.get('model_id')}{basis}: "
                f"{', '.join(locked)}."
            )
        return f"No locked channels found for model {data.get('model_id')}{basis}."

    if intent == "compare":
        lines = [f"Scenario comparison for model {data.get('model_id')}:"]
        best = None
        best_rev = -1.0
        for label, sc in data.get("scenarios", {}).items():
            rev = sc.get("optimised_revenue") or 0
            lines.append(
                f"- {label}: budget=${sc.get('total_budget', 0):,.0f}, "
                f"revenue=${rev:,.2f}, ROAS={sc.get('roas')}"
            )
            if rev > best_rev:
                best_rev = rev
                best = label
        if best:
            lines.append(f"Winner: {best} with highest optimised revenue.")
        return "\n".join(lines)

    if intent == "target_kpi":
        return (
            f"To hit ${data.get('target_revenue', 0):,.0f} revenue on model {data.get('model_id')}, "
            f"required budget is ${data.get('required_budget', 0):,.2f} "
            f"(formula: {data.get('formula', 'n/a')}). "
            f"Optimised revenue at that budget: ${data.get('all_platforms_revenue', 0):,.2f}."
        )

    return json.dumps(data, indent=2, default=str)
