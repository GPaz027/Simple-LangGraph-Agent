from langchain_core.messages import BaseMessage, HumanMessage, AIMessage


def current_turn_tool_calls(messages: list[BaseMessage]) -> int:
    last_human_idx = -1

    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            last_human_idx = i
            break

    if last_human_idx == -1:
        return 0

    count = 0
    for msg in messages[last_human_idx + 1:]:
        if isinstance(msg, AIMessage):
            tool_calls = getattr(msg, "tool_calls", None) or []
            count += len(tool_calls)

    return count


def get_tools_used_in_turn(messages: list[BaseMessage]) -> list[str]:
    last_human_idx = -1

    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            last_human_idx = i
            break

    if last_human_idx == -1:
        return []

    tools = []
    for msg in messages[last_human_idx + 1:]:
        if isinstance(msg, AIMessage):
            tool_calls = getattr(msg, "tool_calls", None) or []
            for call in tool_calls:
                tools.append(call.get("name"))

    return tools


def count_messages(snapshot_values: dict) -> int:
    return len(snapshot_values.get("messages", []))


def get_last_assistant_text(snapshot_values: dict) -> str:
    messages = snapshot_values.get("messages", [])
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            return str(getattr(msg, "content", "")).strip()
    return "[no assistant message found]"


def get_last_assistant_text_from_values(values: dict) -> str:
    messages = values.get("messages", [])
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            return str(getattr(msg, "content", "")).strip()
    return ""