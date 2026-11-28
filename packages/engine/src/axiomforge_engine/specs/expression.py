"""Restricted AST expression parser and safe numerical evaluator.

Never uses Python's ``eval`` or ``exec`` on user-supplied strings.
"""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np


class ExpressionSecurityError(ValueError):
    """Raised when an expression contains disallowed AST nodes or identifiers."""


class ExpressionValidationError(ValueError):
    """Raised when an expression is syntactically invalid or references unknown symbols."""


_BINARY_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_ALLOWED_FUNCS: dict[str, tuple[int, Callable[..., Any]]] = {
    "sin": (1, np.sin),
    "cos": (1, np.cos),
    "tan": (1, np.tan),
    "tanh": (1, np.tanh),
    "exp": (1, np.exp),
    "log": (1, np.log),
    "sqrt": (1, np.sqrt),
    "abs": (1, np.abs),
    "sign": (1, np.sign),
    "min": (2, np.minimum),
    "max": (2, np.maximum),
}

_ALLOWED_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


@dataclass(frozen=True)
class CompiledExpression:
    """Validated, AST-compiled mathematical expression."""

    source: str
    tree: ast.Expression
    referenced_symbols: frozenset[str]
    node_count: int
    _evaluator: Callable[[Mapping[str, float | np.ndarray[Any, Any]]], Any]

    def evaluate(self, env: Mapping[str, float | np.ndarray[Any, Any]]) -> Any:
        """Evaluate the compiled AST against a symbol mapping."""
        return self._evaluator(env)


def _compile_node(node: ast.AST) -> Callable[[Mapping[str, float | np.ndarray[Any, Any]]], Any]:
    if isinstance(node, ast.Constant):
        val = float(node.value)  # type: ignore[arg-type]
        return lambda _env: val
    if isinstance(node, ast.Name):
        ident = node.id
        if ident in _ALLOWED_CONSTANTS:
            c_val = _ALLOWED_CONSTANTS[ident]
            return lambda _env: c_val
        return lambda env: env[ident]
    if isinstance(node, ast.UnaryOp):
        unary_fn = _UNARY_OPS[type(node.op)]
        operand_fn = _compile_node(node.operand)
        return lambda env: unary_fn(operand_fn(env))
    if isinstance(node, ast.BinOp):
        binary_fn = _BINARY_OPS[type(node.op)]
        left_fn = _compile_node(node.left)
        right_fn = _compile_node(node.right)
        return lambda env: binary_fn(left_fn(env), right_fn(env))
    if isinstance(node, ast.Call):
        func_name = node.func.id  # type: ignore[attr-defined]
        _, fn = _ALLOWED_FUNCS[func_name]
        arg_fns = tuple(_compile_node(arg) for arg in node.args)
        if len(arg_fns) == 1:
            a0 = arg_fns[0]
            return lambda env: fn(a0(env))
        a0, a1 = arg_fns[0], arg_fns[1]
        return lambda env: fn(a0(env), a1(env))
    raise ExpressionSecurityError(f"Unsupported AST node during compilation: {type(node).__name__}")


def compile_expression(
    source: str,
    allowed_symbols: frozenset[str] | set[str],
) -> CompiledExpression:
    """Parse, validate, and compile a scalar/vector mathematical expression.

    Args:
        source: Mathematical expression string (e.g. ``"(u - k*x - c*v) / m"``).
        allowed_symbols: Whitelist of valid state, input, and parameter names.
    """
    if not source or not source.strip():
        raise ExpressionValidationError("Expression cannot be empty.")
    if len(source) > 2048:
        raise ExpressionSecurityError("Expression exceeds maximum allowed length (2048 chars).")

    try:
        tree = ast.parse(source.strip(), mode="eval")
    except SyntaxError as exc:
        raise ExpressionValidationError(f"Invalid expression syntax: {exc.msg}") from exc

    referenced: set[str] = set()

    def _validate(node: ast.AST) -> int:
        if isinstance(node, ast.Expression):
            return 1 + _validate(node.body)
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float)) or isinstance(node.value, bool):
                raise ExpressionSecurityError("Only real numeric constants are permitted.")
            if not math.isfinite(float(node.value)):
                raise ExpressionValidationError("Non-finite constants are not permitted.")
            return 1
        if isinstance(node, ast.Name):
            if node.id in _ALLOWED_CONSTANTS:
                return 1
            if node.id not in allowed_symbols:
                raise ExpressionValidationError(
                    f"Unknown or disallowed symbol '{node.id}' in expression '{source}'."
                )
            referenced.add(node.id)
            return 1
        if isinstance(node, ast.BinOp):
            if type(node.op) not in _BINARY_OPS:
                raise ExpressionSecurityError(
                    f"Disallowed binary operator: {type(node.op).__name__}"
                )
            return 1 + _validate(node.left) + _validate(node.right)
        if isinstance(node, ast.UnaryOp):
            if type(node.op) not in _UNARY_OPS:
                raise ExpressionSecurityError(
                    f"Disallowed unary operator: {type(node.op).__name__}"
                )
            return 1 + _validate(node.operand)
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ExpressionSecurityError("Only direct whitelisted function calls are allowed.")
            if node.keywords:
                raise ExpressionSecurityError("Keyword arguments are not allowed in expressions.")
            func_name = node.func.id
            if func_name not in _ALLOWED_FUNCS:
                raise ExpressionSecurityError(f"Disallowed function '{func_name}'.")
            expected_arity, _ = _ALLOWED_FUNCS[func_name]
            if len(node.args) != expected_arity:
                raise ExpressionValidationError(
                    f"Function '{func_name}' expects {expected_arity} argument(s), "
                    f"got {len(node.args)}."
                )
            return 1 + sum(_validate(arg) for arg in node.args)
        raise ExpressionSecurityError(
            f"Disallowed syntax construct '{type(node).__name__}' in expression."
        )

    node_count = _validate(tree)

    return CompiledExpression(
        source=source.strip(),
        tree=tree,
        referenced_symbols=frozenset(referenced),
        node_count=node_count,
        _evaluator=_compile_node(tree.body),
    )
