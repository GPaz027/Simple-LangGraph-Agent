from config.settings import MAX_TOOL_CALLS
from utils.messages import current_turn_tool_calls, count_messages, get_last_assistant_text


def summarize_stream_events(events: list[dict], final_values: dict) -> None:
    executed_nodes = []

    for event in events:
        for node_name in event.keys():
            executed_nodes.append(node_name)

    print("\n--- RUN SUMMARY ---")
    print("Nodes executed:", " -> ".join(executed_nodes) if executed_nodes else "[none]")

    turn_tool_calls = current_turn_tool_calls(final_values.get("messages", []))
    print("Tool calls in this turn:", turn_tool_calls)

    exit_reason = infer_exit_reason(executed_nodes, final_values)
    print("Exit reason:", exit_reason)


def infer_exit_reason(executed_nodes: list[str], final_values: dict) -> str:
    if "handle_tool_error" in executed_nodes:
        return "Exited after tool validation error"

    if "exit" in executed_nodes:
        return f"Exited via loop cap (MAX_TOOL_CALLS={MAX_TOOL_CALLS})"

    messages = final_values.get("messages", [])
    if messages:
        last = messages[-1]
        content = str(getattr(last, "content", "")).strip()
        if content:
            return "Reached END after final assistant response"

    return "Reached END"


def print_replay_snapshot_summary(label: str, snapshot, history_len: int) -> None:
    values = snapshot.values
    print(f"\n--- {label} ---")
    print("Next nodes:", snapshot.next)
    print("Message count:", count_messages(values))
    print("Checkpoint count:", history_len)
    print("Accumulated tool_calls:", values.get("tool_calls", 0))
    print("Accumulated retries:", values.get("retries", 0))
    print("Errors:", values.get("errors", []))
    print("Last assistant message:", get_last_assistant_text(values))