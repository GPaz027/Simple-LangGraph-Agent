from langchain_core.messages import ToolMessage
from langgraph.prebuilt import tools_condition

from graph.state import GraphState
from utils.messages import current_turn_tool_calls
from config.settings import MAX_TOOL_CALLS


def guard_or_continue(state: GraphState):
    return tools_condition(state)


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