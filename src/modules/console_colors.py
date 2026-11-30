"""Console highlighting (ANSI colours)."""

ULTRASINGER_HEAD = "\033[92m[UltraSinger]\033[0m"

_BLUE, _RED, _END = "\033[94m", "\033[91m", "\033[0m"


def blue_highlighted(text: str) -> str:
    return f"{_BLUE}{text}{_END}"


def red_highlighted(text: str) -> str:
    return f"{_RED}{text}{_END}"
