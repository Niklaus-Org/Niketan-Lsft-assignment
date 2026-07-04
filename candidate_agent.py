"""
Budget-optimisation multi-agent system (LangGraph).

Architecture: rule-based intent parser + HITL gates + deterministic tool executors
+ optional OpenAI narration on slimmed data only.
"""

from __future__ import annotations

from graph import run_agent


class Agent:
    def solve(self, prompt: str) -> dict:
        return run_agent(prompt)
