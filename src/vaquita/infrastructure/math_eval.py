import ast
from collections.abc import Callable
import operator
import re
import unicodedata

_CALC_PREFIX = re.compile(
    r"^(?:cuanto es|calcula|calcular|resuelve|resultado de)\s+",
    re.IGNORECASE,
)
_MATH_EXPR = re.compile(r"^[0-9\s+\-*/().%]+$")

_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_math_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_math_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_eval_math_node(node.operand)))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_math_node(node.left)
        right = _eval_math_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large")
        return float(_BIN_OPS[type(node.op)](left, right))
    raise ValueError("Unsupported expression")


def try_calculate(user_input: str) -> str | None:
    stripped = user_input.strip().lstrip("¿").rstrip("?").strip()
    decomposed = unicodedata.normalize("NFD", stripped)
    plain = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    expr = _CALC_PREFIX.sub("", plain).strip()
    if not expr or not _MATH_EXPR.match(expr):
        return None
    if not any(op in expr for op in ("+", "-", "*", "/", "%")):
        return None
    try:
        tree = ast.parse(expr, mode="eval")
        value = _eval_math_node(tree)
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError):
        return None

    if value.is_integer():
        return f"Resultado: {int(value)}."
    return f"Resultado: {value:.6g}."
