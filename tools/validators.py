
def parse_number(value, name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Invalid value for '{name}': expected a number, got {value!r}")