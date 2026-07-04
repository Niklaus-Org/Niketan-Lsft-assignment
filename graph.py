"""LangGraph state machine: rule-based intent + HITL gates + deterministic executors."""

from __future__ import annotations

import time
from typing import Any, Literal, TypedDict

from langgraph.graph import END, StateGraph

import intent as intent_mod
import resolver
import slim
import tools as _tools

_PARAM_ALIASES = {"model_id": "mmmRequestId", "request_id": "mmmRequestId"}


class AgentState(TypedDict, total=False):
    prompt: str
    intent_data: dict[str, Any]
    intent: str
    model_id: str | None
    constraint_name: str | None
    tool_results: dict[str, Any]
    answer: str
    asked_user: bool
    failed: bool
    tool_calls: list[dict[str, Any]]
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int


class Tools:
    """Records tool calls; retries with camelCase params on TypeError (g11)."""

    def __init__(self, trace: list[dict[str, Any]]) -> None:
        self._trace = trace

    def call(self, name: str, **kwargs: Any) -> dict[str, Any]:
        fn = getattr(_tools, name)

        def _invoke(kw: dict[str, Any]) -> dict[str, Any]:
            result = fn(**kw)
            ok = isinstance(result, dict) and result.get("status") == "success"
            self._trace.append({"name": name, "args": kw, "ok": ok})
            return result

        try:
            return _invoke(kwargs)
        except TypeError:
            fixed = dict(kwargs)
            for old, new in _PARAM_ALIASES.items():
                if old in fixed:
                    fixed[new] = fixed.pop(old)
            return _invoke(fixed)


def _model_ref_from_intent(d: dict[str, Any]) -> tuple[str | None, str | None]:
    if d.get("explicit_id"):
        return "explicit", d["explicit_id"]
    return d.get("model_ref"), None


def parse_node(state: AgentState) -> AgentState:
    d = intent_mod.classify_intent(state["prompt"])
    return {**state, "intent_data": d, "intent": d.get("intent", "unknown")}


def validate_node(state: AgentState) -> AgentState:
    d = state["intent_data"]
    intent = state["intent"]

    if intent == "optimise_vague":
        return {
            **state,
            "asked_user": True,
            "answer": (
                "I need more information to optimise your budget. "
                "Which model should I use (or should I use your latest model), "
                "and what total budget amount should I optimise for?"
            ),
        }

    if intent == "conversions_check":
        model_ref, explicit = _model_ref_from_intent(d)
        mid, info = resolver.resolve_model_id(model_ref, explicit_id=explicit)
        if not mid:
            return {**state, "failed": True, "answer": "I could not find a model to check."}
        kpi = (info or {}).get("outcomeKPI", "unknown")
        return {
            **state,
            "asked_user": True,
            "model_id": mid,
            "answer": (
                f"'Conversions' is ambiguous here. Your latest model (id={mid}) measures {kpi}. "
                "Do you want metrics for this model's KPI, or a different Conversions model?"
            ),
        }

    if intent == "unknown":
        return {
            **state,
            "asked_user": True,
            "answer": "I'm not sure what you'd like me to do. Could you clarify your request?",
        }

    return state


def route_after_validate(state: AgentState) -> Literal["hitl", "execute"]:
    if state.get("asked_user") or state.get("failed"):
        return "hitl"
    return "execute"


def execute_node(state: AgentState) -> AgentState:
    trace: list[dict[str, Any]] = list(state.get("tool_calls", []))
    tools = Tools(trace)
    d = state["intent_data"]
    intent = state["intent"]
    meta = resolver.channel_metadata()
    tool_results: dict[str, Any] = {}
    model_id: str | None = state.get("model_id")
    failed = False
    answer = ""

    try:
        if intent == "list":
            res = tools.call("list_models")
            if res.get("status") != "success":
                failed = True
                answer = "Failed to list models."
            else:
                models = slim.slim_models(res["data"])
                models = sorted(models, key=lambda m: m["createdAt"]["seconds"], reverse=True)
                tool_results = {"count": len(models), "models": models}

        elif intent in ("optimise", "forecast_chain", "forecast", "current_budget",
                        "locked_channels", "compare", "target_kpi"):
            model_ref, explicit = _model_ref_from_intent(d)
            kpi = "Revenue" if d.get("model_ref") == "latest_revenue" else None
            mid, _ = resolver.resolve_model_id(model_ref, kpi_filter=kpi, explicit_id=explicit)

            if not mid:
                return {
                    **state,
                    "tool_calls": trace,
                    "failed": True,
                    "answer": f"Model not found{f' (id={explicit})' if explicit else ''}. Cannot proceed.",
                }
            model_id = mid

            if intent == "current_budget":
                res = tools.call("get_current_budget", mmmRequestId=mid)
                if res.get("status") != "success":
                    failed = True
                    answer = f"Could not fetch current budget for model {mid}."
                else:
                    slimmed = slim.slim_budget(res["data"])
                    tool_results = {"model_id": mid, **slimmed}

            elif intent == "locked_channels":
                tools.call("channel_metadata")
                ct = meta.get("constraint_type_ids", {}).get("Current", 0)
                locked_rule = meta.get(
                    "zero_spend_meaning",
                    "a channel with currentBudgetData.spend == 0 is LOCKED",
                )
                # Per-channel spend lives in optimise rows; g10 gives no budget/period.
                # Use quarter — matches run_default_optimise default — budget from tools only.
                bud = tools.call("get_current_budget", mmmRequestId=mid)
                if bud.get("status") != "success":
                    return {
                        **state,
                        "tool_calls": trace,
                        "model_id": mid,
                        "failed": True,
                        "answer": (
                            f"Could not fetch current budget for model {mid}. "
                            "Cannot determine locked channels without grounded budget data."
                        ),
                    }
                quarterly: float | None = None
                for row in bud["data"].get("mmmCurrentBudgetResponseList", []):
                    if row.get("timePeriod") == "quarter":
                        quarterly = float(row["budget"])
                        break
                if quarterly is None or quarterly <= 0:
                    return {
                        **state,
                        "tool_calls": trace,
                        "model_id": mid,
                        "failed": True,
                        "answer": (
                            f"No quarterly current budget found for model {mid}. "
                            "Cannot run locked-channel check without a grounded budget."
                        ),
                    }
                tools.call("run_default_optimise", mmmRequestId=mid, timePeriod="quarter")
                opt = tools.call(
                    "run_constrained_optimise",
                    mmmRequestId=mid,
                    totalBudget=quarterly,
                    constraintType=ct,
                )
                if opt.get("status") != "success":
                    failed = True
                    answer = "Could not load channel data for locked-channel check."
                else:
                    rows = (
                        opt["data"]["dateRangeToResponseMap"]["aggregated_aggregated"]
                        ["mmmBudgetOptimisationResponseList"]
                    )
                    locked = [
                        r["platformName"]
                        for r in rows
                        if r.get("platformName") != "All Platforms"
                        and (r.get("currentBudgetData") or {}).get("spend") == 0
                    ]
                    tool_results = {
                        "model_id": mid,
                        "locked_channels": locked,
                        "time_period": "quarter",
                        "total_budget": quarterly,
                        "locked_rule": locked_rule,
                    }

            elif intent == "compare":
                budgets = d.get("budgets") or []
                tools.call("run_default_optimise", mmmRequestId=mid)
                labels = []
                for b in budgets:
                    label = f"budget_{int(b)}"
                    labels.append(label)
                    ct = meta.get("constraint_type_ids", {}).get("Moderate", 2)
                    tools.call("run_constrained_optimise", mmmRequestId=mid, totalBudget=float(b), constraintType=ct)
                    tools.call("save_scenario", label=label)
                cmp = tools.call("compare_scenarios", labels=labels)
                if cmp.get("status") != "success":
                    failed = True
                    answer = "Failed to compare scenarios."
                else:
                    tool_results = {"model_id": mid, **slim.slim_compare(cmp["data"])}

            elif intent == "target_kpi":
                target = d.get("target_revenue") or 0.0
                inp = tools.call("get_mmm_input", mmmRequestId=mid)
                tools.call("run_default_optimise", mmmRequestId=mid)
                ct = meta.get("constraint_type_ids", {}).get("Moderate", 2)
                probe = tools.call("run_constrained_optimise", mmmRequestId=mid, totalBudget=100_000.0, constraintType=ct)
                if inp.get("status") != "success" or probe.get("status") != "success":
                    failed = True
                    answer = "Failed to compute target budget."
                else:
                    kpi_vals = inp["data"]["kpi"][0]["values"]
                    current_rev = sum(kpi_vals)
                    rows = (
                        probe["data"]["dateRangeToResponseMap"]["aggregated_aggregated"]
                        ["mmmBudgetOptimisationResponseList"]
                    )
                    ap = next(r for r in rows if r.get("platformName") == "All Platforms")
                    all_plat = (ap.get("optimisedBudgetData") or {}).get("response") or 0.0
                    calc = tools.call(
                        "calculate_target_budget",
                        target_revenue=float(target),
                        current_revenue=float(current_rev),
                        all_platform_revenue=float(all_plat),
                    )
                    req = calc["data"]["required_budget"]
                    final = tools.call(
                        "run_constrained_optimise",
                        mmmRequestId=mid,
                        totalBudget=float(req),
                        constraintType=ct,
                    )
                    opt_slim = slim.slim_optimise(final["data"]) if final.get("status") == "success" else {}
                    tool_results = {
                        "model_id": mid,
                        "target_revenue": target,
                        "required_budget": req,
                        "formula": calc["data"].get("formula"),
                        **opt_slim,
                    }

            else:
                # optimise, forecast_chain, forecast
                budget = d.get("budget")
                if budget is None:
                    return {
                        **state,
                        "tool_calls": trace,
                        "asked_user": True,
                        "answer": "What total budget amount should I use for this optimisation?",
                    }
                cname = d.get("constraint") or "moderate"
                ct = resolver.constraint_type_from_text(cname, meta)
                if ct is None:
                    ct = meta.get("constraint_type_ids", {}).get("Moderate", 2)
                    cname = "moderate"

                tools.call("run_default_optimise", mmmRequestId=mid)
                opt = tools.call(
                    "run_constrained_optimise",
                    mmmRequestId=mid,
                    totalBudget=float(budget),
                    constraintType=int(ct),
                )
                if opt.get("status") != "success":
                    failed = True
                    answer = f"Optimisation failed for model {mid}."
                else:
                    tool_results = {
                        "model_id": mid,
                        "budget": budget,
                        "constraint_name": cname,
                        **slim.slim_optimise(opt["data"]),
                    }
                    if intent in ("forecast", "forecast_chain"):
                        fc = tools.call("forecast_revenue", mmmRequestId=mid)
                        if fc.get("status") == "success":
                            tool_results.update(slim.slim_forecast(fc["data"]))

    except Exception as e:
        failed = True
        answer = f"An error occurred: {e}"

    return {
        **state,
        "tool_calls": trace,
        "model_id": model_id,
        "tool_results": tool_results,
        "failed": failed,
        "answer": answer,
        "constraint_name": tool_results.get("constraint_name"),
    }


def route_after_execute(state: AgentState) -> Literal["hitl", "narrate"]:
    if state.get("asked_user") or state.get("failed"):
        return "hitl"
    if not state.get("tool_results") and not state.get("answer"):
        return "hitl"
    return "narrate"


def narrate_node(state: AgentState) -> AgentState:
    if state.get("answer"):
        return state
    tr = state.get("tool_results", {})
    ans, hops, pt, ct = intent_mod.narrate_with_openai(state["prompt"], tr, state["intent"])
    return {
        **state,
        "answer": ans,
        "llm_calls": state.get("llm_calls", 0) + hops,
        "prompt_tokens": state.get("prompt_tokens", 0) + pt,
        "completion_tokens": state.get("completion_tokens", 0) + ct,
    }


def hitl_node(state: AgentState) -> AgentState:
    if not state.get("answer"):
        state = {**state, "answer": "I need more information to proceed."}
        if not state.get("asked_user") and not state.get("failed"):
            state = {**state, "asked_user": True}
    return state


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("parse", parse_node)
    g.add_node("validate", validate_node)
    g.add_node("execute", execute_node)
    g.add_node("narrate", narrate_node)
    g.add_node("hitl", hitl_node)

    g.set_entry_point("parse")
    g.add_edge("parse", "validate")
    g.add_conditional_edges("validate", route_after_validate, {"hitl": "hitl", "execute": "execute"})
    g.add_conditional_edges("execute", route_after_execute, {"hitl": "hitl", "narrate": "narrate"})
    g.add_edge("narrate", END)
    g.add_edge("hitl", END)
    return g.compile()


_GRAPH = None


def run_agent(prompt: str) -> dict[str, Any]:
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build_graph()
    t0 = time.time()
    out = _GRAPH.invoke({
        "prompt": prompt,
        "tool_calls": [],
        "llm_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "asked_user": False,
        "failed": False,
    })
    return {
        "answer": out.get("answer", ""),
        "trace": {
            "tool_calls": out.get("tool_calls", []),
            "llm_calls": out.get("llm_calls", 0),
            "prompt_tokens": out.get("prompt_tokens", 0),
            "completion_tokens": out.get("completion_tokens", 0),
            "latency_s": time.time() - t0,
            "asked_user": bool(out.get("asked_user")),
            "failed": bool(out.get("failed")),
        },
    }
