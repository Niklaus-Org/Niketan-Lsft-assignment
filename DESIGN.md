# DESIGN.md

## Architecture

The agent is a **LangGraph `StateGraph`** over mock MMM tools. Every user prompt flows through four stages: **parse → validate → execute → narrate** (or **hitl** when we must ask or fail). The governing principle is *know, ask, or fail — never guess*: numbers and model IDs come only from `tools.py`; missing inputs trigger HITL; impossible requests set `failed=True`.

### Module responsibilities

| Module | Role | Uses LLM? |
|---|---|---|
| `graph.py` | State machine, routing, tool chains, trace assembly | No (orchestration only) |
| `intent.py` | Intent classification + narration prompt | Narration only |
| `resolver.py` | Model ID resolution, budget parsing, constraint IDs | No |
| `slim.py` | Token control — drop curves, weekly rows, extra fields | No |
| `config.py` | `.env` API key, `USE_OPENAI_NARRATION` toggle | No |
| `tools.py` | Mock MMM APIs — **sole source of truth** for data | No |

---

## How I handled each hard problem

### 1. Orchestration (multi-step tool chains)

**Problem:** Many prompts require ordered sequences — e.g. optimise before forecast, or save scenarios before compare. A free-form ReAct agent can call tools out of order or skip steps.

**Approach:** `execute_node` branches on `intent` and runs **fixed chains**. Optimise/forecast: `run_default_optimise` → `run_constrained_optimise` → optional `forecast_revenue`. Compare (g04): default → constrained optimise per budget → `save_scenario` → `compare_scenarios`. Target KPI (g05): `get_mmm_input` + probe optimise → `calculate_target_budget` → final optimise. Locked channels (g10): `channel_metadata` → `get_current_budget` (real quarterly total) → default → constrained → filter rows where `currentBudgetData.spend == 0`.

**Golden prompts:** g02, g03, g04, g05, g10, g12.

---

### 2. Tool ambiguity (which tool for which question?)

**Problem:** Several tools overlap — `list_models` vs `get_model_details`, budget tools with different scopes.

**Approach:** Intent maps 1:1 to minimal tool sets. “Current budget for latest model” (g06) calls **`get_current_budget(mmmRequestId)`** only — never `list_models` to hunt for a field. Single-model questions resolve ID first via `resolver.resolve_model_id`, then call targeted tools. Listing (g01) is the only path that calls `list_models`.

**Golden prompts:** g01, g06.

---

### 3. Multi-agent design (without agent sprawl)

**Problem:** Assignment asks how you’d split responsibilities across agents.

**Approach:** One LangGraph with four nodes: `parse` (intent), `validate`/`hitl` (safety), `execute` (tool chains), `narrate` (formatting). Python owns routing, validation, and execution; OpenAI is a **narrator**, not a planner. This avoids duplicate agents, inconsistent state, and extra LLM hops.

---

### 4. Token optimisation

**Problem:** Raw tool responses include response curves, weekly breakdowns, and metadata — expensive and distracting for the LLM.

**Approach:** `slim.py` keeps **7 fields per model** (`id`, `modelName`, `outcomeKPI`, etc.); drops `referencePoint` and curves. Optimise rows keep platform name + spend/revenue only. List intent caps at **top 10 models** by `createdAt`. Narration prompt receives compact JSON, not full API payloads.

**Effect:** g01 ~1215 tokens vs what would be 5k+ on raw `list_models`.

---

### 5. Latency and LLM hops

**Problem:** Each LLM call adds seconds of latency; harness counts hops per prompt.

**Approach:** **0 hops** for parse, validate, execute, and all HITL paths. **1 hop** only in `narrate` for successful tool runs. g07/g08/g09 exit at `hitl` with pre-written answers — no OpenAI call. Total harness: **9 hops / 12 prompts**.

---

### 6. Zero hallucination

**Problem:** Agents invent budgets, KPIs, or model IDs when data is missing.

**Approach:** Hard gates: g07 unknown model ID → `failed=True`, no tools after resolution fails. g08 “optimise my budget” with no amount → `asked_user=True`, **no optimise call**. Narration system prompt instructs: use only provided JSON. Template fallback echoes tool numbers verbatim. Trace exposes every `tool_calls` entry for audit.

**Golden prompts:** g07, g08.

---

### 7. Grounding (constraints, locked channels, KPI meaning)

**Problem:** “Moderate constraint”, locked Snapchat, and “conversions” depend on model-specific semantics.

**Approach:** `channel_metadata()` supplies constraint type IDs and the locked definition (`spend == 0`) — never guessed. g10: per-channel spend only exists in optimise rows, so we run default → constrained optimise using the **quarterly budget from `get_current_budget`** (aligned with `run_default_optimise` default). If budget data is missing, **fail loudly** — no `$500k` fallback. Answer cites the grounded rule and budget basis.

**Golden prompts:** g09, g10.

**g09:** resolve latest model, read `outcomeKPI` from tool data, ask user to clarify “conversions” vs that KPI — **no metric invented**.

---

### 8. Param correctness (camelCase recovery)

**Problem:** g11 passes `model_id` (snake_case); mock tools expect `mmmRequestId`.

**Approach:** `Tools.call` catches `TypeError`, remaps via `_PARAM_ALIASES` (`model_id` → `mmmRequestId`), retries once. All internal code uses canonical `mmmRequestId`; recovery handles user/agent parameter drift.

**Golden prompt:** g11.

---

### 9. Internal tools only

**Problem:** Scope is mock `tools.py` — no web search or external APIs.

**Approach:** `execute` only calls functions in `tools.py`. OpenAI receives slimmed tool output and the user prompt — it does not fetch data. No browsing, no fabricated external context.

---

### 10. Harness and evaluation

**Problem:** Need reproducible pass/fail across 12 golden prompts with hop/token metrics.

**Approach:** `python3 harness.py` runs `golden_prompts.json`, checks structural flags (`asked_user`, `failed`, min tool calls), records hops/tokens/latency. Output committed to `harness_output.txt`. Structural PASS is necessary but not sufficient — answer grounding is judged separately per `EVALUATION.md`.

---

## Trade-offs and what I cut

| Choice | Benefit | Cost |
|---|---|---|
| Rule-based intent | 0-hop routing, deterministic on golden set | Fragile on novel phrasing outside patterns |
| Single-turn HITL | Clear ask/fail signals for harness | No interactive follow-up in CLI |
| OpenAI narration only | Grounded prose without planner hallucination | Extra ~1s latency per successful prompt |
| No caching | Simpler code | Re-fetches `list_models` every list request |

**With more time:** interactive HITL loop, per-session model-list cache, harness token ceilings, LLM intent fallback behind a flag, auto-save full traces to `harness_traces.json`.

---

## Results

```
Structural checks passed: 12/12  |  total LLM hops: 9  |  total tokens: 4884
```

Golden model id: `4000000024333747`

| Prompt | Hops | Notes |
|---|---|---|
| g01–g06, g10–g12 | 1 each | Tool chain + narration |
| g07 | 0 | `failed=True` — model not found |
| g08 | 0 | `asked_user=True` — budget missing |
| g09 | 0 | `asked_user=True` — conversions ambiguous |
