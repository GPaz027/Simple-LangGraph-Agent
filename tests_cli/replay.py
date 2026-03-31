from langchain_core.messages import HumanMessage

from observability.summaries import print_replay_snapshot_summary
from utils.messages import count_messages


def run_replay_demo(app, make_config, print_last_assistant_message) -> None:
    thread_id = "demo"
    config = make_config(thread_id)

    print("\n=== REPLAY / RESUME DEMO ===")
    print(f"Using thread_id: {thread_id}")

    state1 = {
        "messages": [HumanMessage(content="Multiply 2 by 5")],
        "tool_calls": 0,
        "retries": 0,
        "errors": [],
    }

    print("\nTurn 1 user message: Multiply 2 by 5")
    result1 = app.invoke(state1, config=config)
    print_last_assistant_message(result1)

    snapshot1 = app.get_state(config)
    history1 = list(app.get_state_history(config))
    print_replay_snapshot_summary("STATE AFTER TURN 1", snapshot1, len(history1))

    state2 = {
        "messages": [HumanMessage(content="Now add 10 to that result")],
        "tool_calls": 0,
        "retries": 0,
        "errors": [],
    }

    print("\nTurn 2 user message: Now add 10 to that result")
    result2 = app.invoke(state2, config=config)
    print_last_assistant_message(result2)

    snapshot2 = app.get_state(config)
    history2 = list(app.get_state_history(config))
    print_replay_snapshot_summary("STATE AFTER TURN 2", snapshot2, len(history2))

    msg_count_1 = count_messages(snapshot1.values)
    msg_count_2 = count_messages(snapshot2.values)

    print("\n--- REPLAY DEMO SUMMARY ---")
    print(f"Thread used in both turns: {thread_id}")
    print(f"Message count grew: {msg_count_1} -> {msg_count_2}")
    print(f"Checkpoint history grew: {len(history1)} -> {len(history2)}")

    if msg_count_2 > msg_count_1 and len(history2) > len(history1):
        print("Replay/resume verified: the second run continued from the persisted thread state.")
    else:
        print("Replay/resume could not be verified from the observed state growth.")