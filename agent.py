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
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            count += 1

    return count

TOOLS = [add, multiply]
MAX_TOOL_CALLS = 5

# ==============================
# MODEL + NODES
# ==============================

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).bind_tools(TOOLS) 
# Use tool_choice="required" to enforce the model to use tools.
# Warning: This makes the model repeat itself, so it reaches MAX_TOOL_CALLS in a couple of seconds.

def agent(state: GraphState) -> GraphState:
    resp = llm.invoke(state["messages"])
    inc = 1 if getattr(resp, "tool_calls", None) else 0
    return {"messages": [resp], "tool_calls": inc}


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


def handle_tool_error(state: GraphState) -> GraphState:
    last = state["messages"][-1]

    raw_error = str(getattr(last, "content", "Unknown tool error")).strip()

    friendly = (
        "I couldn't complete the calculation because one of the tool inputs was invalid. "
        f"Details: {raw_error}"
    )

    return {
        "errors": [raw_error],
        "retries": 1,
        "messages": [AIMessage(content=friendly)],
    }


# ==============================
# GRAPH
# ==============================

def build_app():
    graph = StateGraph(GraphState)

    tool_node = ToolNode(TOOLS, handle_tool_errors=True)

    graph.add_node("agent", agent)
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
    print(f"Current thread: {thread_id}")
    print("Commands:")
    print("  /new <thread_id>   -> switch to another thread")
    print("  /thread            -> show current thread")
    print("  /state             -> show current persisted state")
    print("  /history           -> show checkpoint history")
    print("  /stream on|off     -> enable or disable streaming mode")
    print("  /help              -> show commands")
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


def run_turn(app, thread_id: str, user_text: str, stream_mode: bool) -> None:
    config = make_config(thread_id)

    state = {
        "messages": [HumanMessage(content=user_text)],
        "tool_calls": 0,
        "retries": 0,
        "errors": []
    }

    if stream_mode:
        print("\n--- STREAM ---")
        final_event = None
        for event in app.stream(state, config=config):
            final_event = event
            print(event)

        # Show final snapshot
        snapshot = app.get_state(config)
        values = snapshot.values
        print_last_assistant_message(values)
    else:
        result = app.invoke(state, config=config)
        print_last_assistant_message(result)


def run_cli(app) -> None:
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

        run_turn(
            app=app,
            thread_id=current_thread_id,
            user_text=user_input,
            stream_mode=stream_mode,
        )


if __name__ == "__main__":
    app = build_app()
    run_cli(app)
