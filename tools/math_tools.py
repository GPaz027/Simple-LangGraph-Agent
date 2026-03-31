from langchain_core.tools import tool
from tools.validators import parse_number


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

TOOLS = [add, multiply]