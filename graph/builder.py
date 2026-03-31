from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import InMemorySaver

from graph.state import GraphState
from graph.nodes import make_agent_node, exit_node, handle_tool_error
from graph.routes import guard_or_continue, route_after_tools
from tools.math_tools import TOOLS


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