"""Tests for the Python execution visualizer (visualize_service.py)."""

from __future__ import annotations

from types import SimpleNamespace

from app.schemas.visualize import VisualizeRequest, VisualizeResponse
from app.services.visualize_service import (
    EXEC_TIMEOUT_SEC,
    MAX_STEPS,
    SAFE_BUILTINS,
    VisualizeService,
    _ExecutionTracer,
    _validate_code,
)


def _trace(code: str, stdin: str = "") -> VisualizeResponse:
    return VisualizeService().trace(VisualizeRequest(code=code, stdin=stdin))


class TestNormalExecution:
    def test_simple_assignment(self):
        result = _trace("x = 42\ny = x + 1")
        assert result.error is None
        all_vars = {}
        for step in result.steps:
            all_vars.update(step.variables)
        assert "x" in all_vars and "y" in all_vars

    def test_for_loop_produces_steps(self):
        result = _trace("total = 0\nfor i in range(5):\n    total += i")
        assert result.error is None
        assert len(result.steps) > 3

    def test_function_call_shows_call_stack(self):
        result = _trace("def add(a, b):\n    return a + b\nresult = add(3, 4)")
        assert result.error is None
        assert any("add()" in f for s in result.steps for f in s.call_stack)

    def test_recursion_depth_tracked(self):
        code = "def fib(n):\n    if n <= 1:\n        return n\n    return fib(n-1) + fib(n-2)\nfib(4)"
        result = _trace(code)
        assert result.error is None
        assert result.recursion_depth >= 2

    def test_source_lines_and_step_fields(self):
        result = _trace("x = 1\ny = 2")
        assert result.source_lines == ["x = 1", "y = 2"]
        s = result.steps[0]
        assert isinstance(s.step, int) and s.event in ("line", "call", "return")


class TestTimeoutAndStepLimits:
    def test_infinite_loop_stopped(self):
        result = _trace("x = 0\nwhile True:\n    x += 1")
        assert result.error is not None
        assert len(result.steps) <= MAX_STEPS + 10

    def test_large_loop_capped_at_max_steps(self):
        result = _trace("x = 0\nfor i in range(1000):\n    x += 1")
        assert result.error is not None
        assert len(result.steps) <= MAX_STEPS + 10

    def test_deep_recursion_stopped(self):
        result = _trace("def f(n):\n    return f(n+1)\nf(0)")
        assert result.error is not None

    def test_constants_bounded(self):
        assert 50 <= MAX_STEPS <= 1000
        assert 1.0 <= EXEC_TIMEOUT_SEC <= 30.0

    def test_variable_repr_truncated(self):
        result = _trace("x = list(range(200))")
        assert result.error is None
        for step in result.steps:
            if "x" in step.variables:
                assert len(step.variables["x"]) <= 125
                break


class TestSecurityBlocking:
    def test_imports_blocked(self):
        for snippet in ("import os", "import subprocess", "from os import path", "import socket", "import sys"):
            result = _trace(snippet)
            assert result.error is not None and result.steps == []

    def test_dangerous_builtins_absent(self):
        for name in ("exec", "eval", "compile", "open", "__import__", "input"):
            assert name not in SAFE_BUILTINS

    def test_open_and_dunder_import_fail(self):
        assert _trace('f = open("/etc/passwd", "r")\ndata = f.read()').error is not None
        assert _trace('__import__("os")').error is not None

    def test_restricted_ast_nodes_blocked(self):
        for snippet in (
            "class Foo:\n    pass",
            "try:\n    x = 1\nexcept:\n    pass",
            "f = lambda x: x + 1",
            "with open('x') as f:\n    pass",
            "def gen():\n    yield 1",
            "x = 1\ndel x",
            "x = 1\ndef f():\n    global x\n    x = 2",
        ):
            result = _trace(snippet)
            assert result.error is not None and result.steps == []


class TestValidateCode:
    def test_valid_and_invalid_constructs(self):
        assert _validate_code("for i in range(5):\n    pass") is None
        assert _validate_code("if True:\n    x = 1\nelse:\n    x = 2") is None
        assert _validate_code("def f(x):\n    return x") is None
        assert _validate_code("if True") is not None


class TestExecutionTracerEdgeCases:
    def _fake_frame(
        self,
        *,
        filename: str = "<user_code>",
        name: str = "fn",
        lineno: int = 1,
        f_locals: dict | None = None,
        f_back=None,
    ):
        return SimpleNamespace(
            f_code=SimpleNamespace(co_filename=filename, co_name=name),
            f_lineno=lineno,
            f_locals=f_locals or {},
            f_back=f_back,
        )

    def test_ignores_non_user_code_and_non_traced_events(self):
        tracer = _ExecutionTracer(["x = 1"])
        frame = self._fake_frame(filename="<stdlib>")
        assert tracer.trace(frame, "line", None) == tracer.trace
        assert tracer.trace(self._fake_frame(), "exception", None) == tracer.trace
        assert tracer.steps == []

    def test_records_call_return_out_of_range_lineno_and_filters_private_locals(self):
        class BadRepr:
            def __repr__(self):
                raise RuntimeError("nope")

        outer = self._fake_frame(filename="<user_code>", name="<module>", lineno=1)
        framework = self._fake_frame(filename="fastapi.py", name="run", lineno=99, f_back=outer)
        inner = self._fake_frame(
            filename="<user_code>",
            name="helper",
            lineno=99,
            f_locals={"_hidden": 1, "ok": "v", "bad": BadRepr(), "big": "a" * 200},
            f_back=framework,
        )
        tracer = _ExecutionTracer(["x = 1"])
        tracer.trace(inner, "call", None)
        tracer.trace(inner, "return", None)
        assert [s.event for s in tracer.steps] == ["call", "return"]
        assert tracer.steps[0].line_content == ""
        assert "_hidden" not in tracer.steps[0].variables
        assert tracer.steps[0].variables["bad"] == "<unrepresentable>"
        assert tracer.steps[0].variables["big"].endswith("...")
        assert len(tracer.steps[0].variables["big"]) == 120
        # Framework frame excluded; call stack ordered outer -> inner.
        assert tracer.steps[0].call_stack == ["<module>():1", "helper():99"]
        assert tracer._max_depth == 2

    def test_timeout_and_max_steps_raise_timeout_error(self):
        import pytest

        tracer_timeout = _ExecutionTracer(["x = 1"], timeout_sec=-1.0)
        with pytest.raises(TimeoutError, match="timed out"):
            tracer_timeout.trace(self._fake_frame(), "line", None)

        tracer_steps = _ExecutionTracer(["x = 1"])
        tracer_steps._step_count = MAX_STEPS
        with pytest.raises(TimeoutError, match="Maximum trace steps"):
            tracer_steps.trace(self._fake_frame(), "line", None)

    def test_runtime_error_returns_traceback_and_restores_stdin(self):
        import sys

        original_stdin = sys.stdin
        result = _trace("x = 1 / 0", stdin="42\n")
        assert result.error is not None
        assert "ZeroDivisionError" in result.error
        assert sys.stdin is original_stdin

    def test_compile_syntax_error_after_validation_handled(self):
        # 'return' outside a function passes ast.parse and AST node checks, fails compile()!
        result = _trace("return 1")
        assert result.error is not None
        assert result.steps == []
        assert "outside function" in result.error.lower()

    def test_print_and_return_events_execute_cleanly(self, capsys):
        result = _trace("def double(n):\n    print(n)\n    return n * 2\nans = double(5)")
        assert result.error is None
        assert capsys.readouterr().out.strip() == "5"
        assert any(s.event == "return" for s in result.steps)
        assert any(s.variables.get("ans") == "10" for s in result.steps)
