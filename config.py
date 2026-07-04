"""Load OpenAI API key from environment or .env (supports OPENAI_API_KEY=sk-... or raw sk-... line)."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

_ENV_PATHS = [
    Path(__file__).resolve().parent / ".env",
    Path(__file__).resolve().parent.parent / ".env",
    Path.cwd() / ".env",
]


def _load_env_files() -> None:
    for path in _ENV_PATHS:
        if path.exists():
            load_dotenv(path)


def get_openai_api_key() -> str | None:
    _load_env_files()
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        return key.strip()
    # Support .env with only a raw key line: sk-...
    for path in _ENV_PATHS:
        if not path.exists():
            continue
        text = path.read_text().strip()
        if text.startswith("sk-"):
            return text
    return None


def use_openai_narration() -> bool:
    """Use OpenAI when a key is set. Set USE_OPENAI_NARRATION=0 to force template answers."""
    _load_env_files()
    flag = os.environ.get("USE_OPENAI_NARRATION", "").strip().lower()
    if flag in ("0", "false", "no"):
        return False
    return get_openai_api_key() is not None
