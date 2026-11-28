"""Security and validation tests for the restricted AST expression compiler."""

import pytest

from axiomforge_engine.specs import (
    ExpressionSecurityError,
    ExpressionValidationError,
    compile_expression,
)


@pytest.mark.security
@pytest.mark.parametrize(
    "malicious",
    [
        "__import__('os').system('echo pwned')",
        "eval('1+1')",
        "x.__class__.__mro__",
        "[x for x in range(10)]",
        "(lambda z: z + 1)(x)",
        "open('/etc/passwd')",
        "sin(x, y=1)",
    ],
)
def test_restricted_grammar_blocks_code_injection(malicious: str) -> None:
    with pytest.raises((ExpressionSecurityError, ExpressionValidationError)):
        compile_expression(malicious, {"x", "y"})


@pytest.mark.unit
def test_valid_physics_expression_evaluates_accurately() -> None:
    expr = compile_expression(
        "(u - k*x - c*v - Fc*tanh(v/vs)) / m", {"u", "k", "x", "c", "v", "Fc", "vs", "m"}
    )
    val = expr.evaluate(
        {"u": 2.0, "k": 8.0, "x": 0.1, "c": 0.4, "v": 0.0, "Fc": 0.5, "vs": 0.05, "m": 2.0}
    )
    assert val == pytest.approx(0.6)
