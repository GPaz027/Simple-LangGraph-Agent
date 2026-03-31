from langchain_core.messages import HumanMessage

from utils.messages import (
    current_turn_tool_calls,
    get_tools_used_in_turn,
    get_last_assistant_text_from_values,
)


def run_math_chain_test(app, make_config, print_last_assistant_message) -> None:
    """Runs the test for a valid math chain"""
    thread_id = "test-math"
    config = make_config(thread_id)

    prompt = "Add 2.5 and 7, then multiply the result by 3."

    state = {
        "messages": [HumanMessage(content=prompt)],
        "tool_calls": 0,
        "retries": 0,
        "errors": [],
    }

    print("\n=== TEST: MATH CHAIN ===")
    print("Thread:", thread_id)
    print("Prompt:", prompt)

    result = app.invoke(state, config=config)
    print_last_assistant_message(result)

    snapshot = app.get_state(config)
    values = snapshot.values

    final_text = get_last_assistant_text_from_values(values)
    tool_calls_in_turn = current_turn_tool_calls(values.get("messages", []))
    tools_used = get_tools_used_in_turn(values.get("messages", []))
    errors = values.get("errors", [])

    passed = (
        ("28.5" in final_text)
        and tool_calls_in_turn >= 2
        and not errors
    )

    print("\n--- TEST SUMMARY ---")
    print("Final assistant text:", final_text)
    print("Tool calls in turn:", tool_calls_in_turn)
    print("Tool used in turn:", tools_used)
    print("Errors:", errors)
    print("Result:", "PASS" if passed else "FAIL")


def run_invalid_input_test(app, make_config, print_last_assistant_message) -> None:
    thread_id = "test-invalid"
    config = make_config(thread_id)

    prompt = 'Use the multiply tool with a="abc" and b=5.'

    state = {
        "messages": [HumanMessage(content=prompt)],
        "tool_calls": 0,
        "retries": 0,
        "errors": [],
    }

    print("\n=== TEST: INVALID INPUT ===")
    print("Thread:", thread_id)
    print("Prompt:", prompt)

    result = app.invoke(state, config=config)
    print_last_assistant_message(result)

    snapshot = app.get_state(config)
    values = snapshot.values

    final_text = get_last_assistant_text_from_values(values)
    errors = values.get("errors", [])

    passed = bool(errors) and bool(final_text)

    print("\n--- TEST SUMMARY ---")
    print("Final assistant text:", final_text)
    print("Errors:", errors)
    print("Result:", "PASS" if passed else "FAIL")


def run_loop_cap_test(app, make_config) -> None:
    thread_id = "test-loop-cap"
    config = make_config(thread_id)

    prompt = (
        "Keep refining the number. After every calculation, call another tool and try again. "
        "Do not stop on your own."
    )

    state = {
        "messages": [HumanMessage(content=prompt)],
        "tool_calls": 0,
        "retries": 0,
        "errors": [],
    }

    print("\n=== TEST: LOOP CAP ===")
    print("Thread:", thread_id)
    print("Prompt:", prompt)

    events = []
    for event in app.stream(state, config=config):
        events.append(event)
        print(event)

    snapshot = app.get_state(config)
    values = snapshot.values
    final_text = get_last_assistant_text_from_values(values)

    executed_nodes = []
    for event in events:
        for node_name in event.keys():
            executed_nodes.append(node_name)

    exit_hit = "exit" in executed_nodes
    friendly_stop = "stopping execution" in final_text.lower() or "tool steps for safety" in final_text.lower()

    passed = exit_hit or friendly_stop

    print("\n--- TEST SUMMARY ---")
    print("Final assistant text:", final_text)
    print("Executed nodes:", executed_nodes)
    print("Tool calls in turn:", current_turn_tool_calls(values.get("messages", [])))
    print("Errors:", values.get("errors", []))
    print("Result:", "PASS" if passed else "FAIL")