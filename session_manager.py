"""Browser-session scoped conversations; no disk persistence or shared history."""
from __future__ import annotations

from copy import deepcopy
from uuid import uuid4

MAX_CONVERSATIONS = 20
MAX_MESSAGES = 40


def create_workspace() -> dict:
    workspace = {"session_id": uuid4().hex, "active_id": "", "conversations": {}}
    return add_conversation(workspace)


def add_conversation(workspace: dict) -> dict:
    workspace = deepcopy(workspace)
    conversations = workspace["conversations"]
    while len(conversations) >= MAX_CONVERSATIONS:
        del conversations[next(iter(conversations))]
    conversation_id = uuid4().hex
    conversations[conversation_id] = {"title": "New conversation", "messages": [], "result": {}}
    workspace["active_id"] = conversation_id
    return workspace


def active_conversation(workspace: dict) -> dict:
    return workspace["conversations"][workspace["active_id"]]


def conversation_choices(workspace: dict, search: str = "") -> list[tuple[str, str]]:
    return [(item["title"], key) for key, item in reversed(list(workspace["conversations"].items()))
            if search.casefold() in item["title"].casefold()]


def save_turn(workspace: dict, messages: list, result: dict) -> dict:
    workspace = deepcopy(workspace)
    conversation = active_conversation(workspace)
    conversation["messages"] = deepcopy(messages[-MAX_MESSAGES:])
    conversation["result"] = deepcopy(result)
    if result.get("activity_markdown"):
        activities = conversation.setdefault("activities", [])
        activities.append(result["activity_markdown"])
        del activities[:max(0, len(activities) - MAX_MESSAGES // 2)]
    first_user = next((m["content"] for m in messages if m["role"] == "user"), "New conversation")
    conversation["title"] = first_user[:64]
    return workspace


def clear_conversation(workspace: dict) -> dict:
    workspace = deepcopy(workspace)
    workspace["conversations"][workspace["active_id"]] = {
        "title": "New conversation", "messages": [], "result": {}}
    return workspace


def select_conversation(workspace: dict, conversation_id: str) -> dict:
    workspace = deepcopy(workspace)
    if conversation_id in workspace["conversations"]:
        workspace["active_id"] = conversation_id
    return workspace
