from __future__ import annotations
import operator
from dotenv import load_dotenv
from functools import partial
from typing import TypedDict, Annotated, List
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import InMemorySaver


load_dotenv()

# ==============================
# STATE
# ==============================

class GraphState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    tool_calls: Annotated[int, operator.add]
    retries: Annotated[int, operator.add]
    errors: Annotated[List[str], operator.add]

# ==============================
# TOOLS AND VALIDATORS
# ==============================

@tool
def add(a: float, b: float) -> float:
    """Return a + b."""
    a_parsed = parse_number(a, "a")
    b_parsed = parse_number(b, "b")
    return a_parsed + b_parsed

@tool
def multiply(a: float, b: float) -> float:
    """Return a * b."""
    a_parsed = parse_number(a, "a")
    b_parsed = parse_number(b, "b")
    return a_parsed * b_parsed

def parse_number(value, name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Invalid value for '{name}': expected a number, got {value!r}")
    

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


def run_turn_stream(app, config: dict, state: dict) -> None:
    print("\n--- STREAM ---")

    events = []
    for event in app.stream(state, config=config):
        events.append(event)
        print(event)

    snapshot = app.get_state(config)
    final_values = snapshot.values

    print_last_assistant_message(final_values)
    summarize_stream_events(events, final_values)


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

TOOLS = [add, multiply]
MAX_TOOL_CALLS = 5

# ==============================
# MODEL + NODES
# ==============================

#llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).bind_tools(TOOLS) 
# Use tool_choice="required" to enforce the model to use tools.
# Warning: This makes the model repeat itself, so it reaches MAX_TOOL_CALLS in a couple of seconds.

def make_agent_node(force_tools: bool = False):
    if force_tools:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).bind_tools(
            TOOLS,
            tool_choice="required"
        )
    else:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).bind_tools(TOOLS)

    def agent(state: GraphState) -> GraphState:
        resp = llm.invoke(state["messages"])
        inc = 1 if getattr(resp, "tool_calls", None) else 0
        return {"messages": [resp], "tool_calls": inc}

    return agent

#def agent(state: GraphState) -> GraphState:
#    resp = llm.invoke(state["messages"])
#    inc = 1 if getattr(resp, "tool_calls", None) else 0
#    return {"messages": [resp], "tool_calls": inc}


def guard_or_continue(state: GraphState):
    return tools_condition(state)


def exit_node(_: GraphState) -> GraphState:
    return {
        "messages": [
            AIMessage(content=f"Stopping execution after {MAX_TOOL_CALLS} tool steps for safety.")
        ]
    }


def route_after_tools(state: GraphState):
    last = state["messages"][-1]

    if isinstance(last, ToolMessage):
        status = getattr(last, "status", None)
        content = str(getattr(last, "content", ""))

        if status == "error" or "invalid value for" in content.lower() or "error" in content.lower():
            return "handle_tool_error"
        
    if current_turn_tool_calls(state["messages"]) >= MAX_TOOL_CALLS:
            return "exit"
    
    return "agent"


def classify_tool_error(raw_error: str) -> tuple[str, str]:
    text = raw_error.lower()

    if "invalid value for" in text or "expected a number" in text or "input should be a valid number" in text:
        structured = "VALIDATION_ERROR: invalid numeric input"
        friendly = (
            "I couldn't complete the calculation because one of the inputs was not a valid number. "
            "Please try again using numeric values only, for example: 'multiply 3 by 5'."
        )
        return structured, friendly

    structured = "FATAL_ERROR: tool execution failed"
    friendly = (
        "I couldn't complete the calculation because the tool failed unexpectedly. "
        "Please try again or rephrase the request."
    )
    return structured, friendly


def handle_tool_error(state: GraphState) -> GraphState:
    last = state["messages"][-1]

    raw_error = str(getattr(last, "content", "Unknown tool error")).strip()

    structured_error, friendly_message = classify_tool_error(raw_error)

    return {
        "errors": [structured_error],
        "retries": 1,
        "messages": [AIMessage(content=friendly_message)],
    }


# ==============================
# GRAPH
# ==============================

def build_app(force_tools: bool = False):
    graph = StateGraph(GraphState)

    agent_node = make_agent_node(force_tools=force_tools)
    tool_node = ToolNode(TOOLS, handle_tool_errors=True)

    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.add_node("handle_tool_error", handle_tool_error)
    graph.add_node("exit", exit_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        guard_or_continue,
        {
            "tools": "tools", 
            END: END
        },
    )

    graph.add_conditional_edges(
        "tools",
        route_after_tools,
        {
            "agent": "agent",
            "handle_tool_error": "handle_tool_error",
            "exit": "exit"
        }
    )

    graph.add_edge("handle_tool_error", END)

    checkpointer = InMemorySaver()
    return graph.compile(checkpointer=checkpointer)

# =========================
# CLI HELPERS
# =========================

def make_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}

def print_welcome(thread_id: str) -> None:
    print("=" * 60)
    print("LangGraph CLI Chat")
    print("Author: Gonzalo Paz")
    print(f"Current thread: {thread_id}")
    print("Commands:")
    print("  /new <thread_id>   -> switch to another thread")
    print("  /thread            -> show current thread")
    print("  /state             -> show current persisted state")
    print("  /history           -> show checkpoint history")
    print("  /stream on|off     -> enable or disable streaming mode")
    print("  /help              -> show commands")
    print("  /test_math_chain   -> run acceptance test for the math chain case")
    print("  /test_replay        -> run a replay/resume demo on thread 'demo'")
    print("  /test_invalid_input -> run acceptance test for invalid tool input")
    print("  /test_loop_cap     -> run acceptance test for loop cap / safe exit")
    print("  /exit              -> quit")
    print("=" * 60)


def print_last_assistant_message(result_state: dict) -> None:
    messages = result_state.get("messages", [])
    if not messages:
        print("\nAssistant: [no messages returned]")
        return

    last = messages[-1]
    content = getattr(last, "content", "")
    print(f"\nAssistant: {content}")


def show_state(app, config: dict) -> None:
    snapshot = app.get_state(config)
    print("\n--- CURRENT STATE ---")
    print("Next nodes:", snapshot.next)
    print("Values:")
    print(snapshot.values)


def show_history(app, config: dict) -> None:
    history = list(app.get_state_history(config))
    print(f"\n--- CHECKPOINT HISTORY ({len(history)} checkpoints) ---")
    for idx, checkpoint in enumerate(history, start=1):
        print(f"\nCheckpoint #{idx}")
        print("Config:", checkpoint.config)
        print("Next:", checkpoint.next)
        print("Values keys:", list(checkpoint.values))


def count_messages(snapshot_values: dict) -> int:
    return len(snapshot_values.get("messages", []))


def get_last_assistant_text(snapshot_values: dict) -> str:
    messages = snapshot_values.get("messages", [])
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            return str(getattr(msg, "content", "")).strip()
    return "[no assistant message found]"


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


def run_replay_demo(app) -> None:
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


def run_turn(app, thread_id: str, user_text: str, stream_mode: bool) -> None:
    config = make_config(thread_id)

    state = {
        "messages": [HumanMessage(content=user_text)],
        "tool_calls": 0,
        "retries": 0,
        "errors": []
    }

    if stream_mode:
        run_turn_stream(app, config=config, state=state)
    else:
        result = app.invoke(state, config=config)
        print_last_assistant_message(result)


def run_cli(app, app_forced) -> None:
    current_thread_id = "session-1"
    stream_mode = False

    print_welcome(current_thread_id)

    while True:
        user_input = input("\nYou: ").strip()

        if not user_input:
            continue

        if user_input == "/exit":
            print("Bye.")
            break

        if user_input == "/help":
            print_welcome(current_thread_id)
            continue

        if user_input == "/thread":
            print(f"Current thread: {current_thread_id}")
            continue

        if user_input.startswith("/new "):
            new_thread = user_input[5:].strip()
            if not new_thread:
                print("Usage: /new <thread_id>")
                continue
            current_thread_id = new_thread
            print(f"Switched to thread: {current_thread_id}")
            continue

        if user_input == "/state":
            show_state(app, make_config(current_thread_id))
            continue

        if user_input == "/history":
            show_history(app, make_config(current_thread_id))
            continue

        if user_input == "/stream on":
            stream_mode = True
            print("Streaming mode enabled.")
            continue

        if user_input == "/stream off":
            stream_mode = False
            print("Streaming mode disabled.")
            continue
        
        if user_input == "/test_replay":
            run_replay_demo(app)
            continue

        if user_input == "/test_math_chain":
            run_math_chain_test(app)
            continue

        if user_input == "/test_invalid_input":
            run_invalid_input_test(app_forced)
            continue

        if user_input == "/test_loop_cap":
            run_loop_cap_test(app_forced)
            continue

        run_turn(
            app=app,
            thread_id=current_thread_id,
            user_text=user_input,
            stream_mode=stream_mode,
        )

# =========================
# TESTS
# =========================

def get_last_assistant_text_from_values(values: dict) -> str:
    messages = values.get("messages", [])
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            return str(getattr(msg, "content", "")).strip()
    return ""


def run_math_chain_test(app) -> None:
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


def run_invalid_input_test(app) -> None:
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


def run_loop_cap_test(app) -> None:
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



if __name__ == "__main__":
    app = build_app(force_tools=False)
    app_forced = build_app(force_tools=True)
    run_cli(app, app_forced)
