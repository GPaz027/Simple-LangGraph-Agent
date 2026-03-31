from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage

from graph.state import GraphState
from tools.math_tools import TOOLS
from config.settings import MAX_TOOL_CALLS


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


def exit_node(_: GraphState) -> GraphState:
    return {
        "messages": [
            AIMessage(content=f"Stopping execution after {MAX_TOOL_CALLS} tool steps for safety.")
        ]
    }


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