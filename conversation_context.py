"""Small reference-only context window, deliberately separate from evidence."""
from __future__ import annotations

MAX_CONTEXT_MESSAGES = 8
MAX_CONTEXT_CHARACTERS = 6000
MAX_MESSAGE_CHARACTERS = 1500


def bounded_history(history: object) -> list[dict[str, str]]:
    if not isinstance(history, list):
        return []
    selected = []
    remaining = MAX_CONTEXT_CHARACTERS
    for item in reversed(history[-MAX_CONTEXT_MESSAGES:]):
        if not isinstance(item, dict) or item.get("role") not in {"user", "assistant"}:
            continue
        content = item.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        content = content[:min(MAX_MESSAGE_CHARACTERS, remaining)]
        if not content:
            break
        selected.append({"role": item["role"], "content": content})
        remaining -= len(content)
    return list(reversed(selected))
