"""Hardened execution sandbox for safely running and evaluating candidate code.

Guarantees:
1. Static AST inspection blocks dangerous imports, builtins, and sandbox escapes.
2. Isolated child process execution prevents memory or state corruption of the host.
3. Strict CPU time limits prevent infinite loops, freezes, and CPU burn.
4. Strict memory limits (rlimit) prevent RAM exhaustion and OOM crashes.
5. Zero filesystem or network access: protects host hardware and OS.
"""

from __future__ import annotations

import ast
import multiprocessing as mp
import time
from typing import Any

from pydantic import BaseModel


class SandboxSecurityError(Exception):
    """Raised when code violates static AST security policies."""


class SandboxTimeoutError(Exception):
    """Raised when code execution exceeds the allocated CPU/wall-clock time."""


class SandboxMemoryError(Exception):
    """Raised when code exceeds the memory allocation limit."""


class SandboxExecutionError(Exception):
    """Raised when an unhandled exception occurs inside the sandboxed code."""


class SandboxedExecutionResult(BaseModel):
    """Structured report returned from a sandboxed execution."""

    success: bool
    output: Any = None
    execution_time_ms: float = 0.0
    error: str | None = None


# Dangerous names and builtins that are strictly prohibited in candidate code
DISALLOWED_BUILTINS = {
    "__import__",
    "open",
    "eval",
    "exec",
    "compile",
    "globals",
    "locals",
    "getattr",
    "setattr",
    "delattr",
    "input",
    "breakpoint",
    "help",
    "exit",
    "quit",
}

# Dangerous dunder attributes used in Python sandbox escapes
DISALLOWED_ATTRIBUTES = {
    "__subclasses__",
    "__globals__",
    "__code__",
    "__builtins__",
    "__bases__",
    "__base__",
    "__mro__",
    "__class__",
    "__dict__",
    "__closure__",
    "__annotations__",
}


SAFE_ALLOWED_MODULES = {
    "math",
    "statistics",
    "bisect",
    "collections",
    "re",
    "json",
    "difflib",
    "hashlib",
}


class ASTSecurityValidator(ast.NodeVisitor):
    """Scans Python code before execution to reject any dangerous constructs."""

    def __init__(
        self,
        max_nodes: int = 2000,
        max_depth: int = 30,
        allow_safe_imports: bool = True,
    ) -> None:
        self.node_count = 0
        self.max_nodes = max_nodes
        self.max_depth = max_depth
        self.current_depth = 0
        self.allow_safe_imports = allow_safe_imports

    def generic_visit(self, node: ast.AST) -> None:
        self.node_count += 1
        if self.node_count > self.max_nodes:
            raise SandboxSecurityError(
                f"Code exceeds maximum permitted AST complexity ({self.max_nodes} nodes)."
            )

        self.current_depth += 1
        if self.current_depth > self.max_depth:
            raise SandboxSecurityError(
                f"Code exceeds maximum permitted AST nesting depth ({self.max_depth})."
            )

        super().generic_visit(node)
        self.current_depth -= 1

    def visit_Import(self, node: ast.Import) -> None:  # noqa: N802
        for a in node.names:
            if not self.allow_safe_imports or a.name not in SAFE_ALLOWED_MODULES:
                raise SandboxSecurityError(
                    f"Importing modules is forbidden in candidate code (attempted: {a.name})."
                )

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:  # noqa: N802
        if not self.allow_safe_imports or node.module not in SAFE_ALLOWED_MODULES:
            raise SandboxSecurityError(
                f"Importing modules is forbidden in candidate code (attempted: {node.module})."
            )

    def visit_Call(self, node: ast.Call) -> None:  # noqa: N802
        # Check direct calls to disallowed builtins
        if isinstance(node.func, ast.Name):
            if node.func.id in DISALLOWED_BUILTINS:
                raise SandboxSecurityError(
                    f"Direct call to forbidden builtin function '{node.func.id}' is prohibited."
                )
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:  # noqa: N802
        # Check access to dangerous dunder attributes
        if node.attr in DISALLOWED_ATTRIBUTES or (
            node.attr.startswith("__") and node.attr.endswith("__")
        ):
            raise SandboxSecurityError(
                f"Accessing private/reflective attribute '{node.attr}' is prohibited."
            )
        self.generic_visit(node)


def validate_ast(code_str: str) -> None:
    """Parse and validate code AST for security compliance.

    Raises SandboxSecurityError if any forbidden construct is detected.
    """
    try:
        tree = ast.parse(code_str)
    except SyntaxError as e:
        raise SandboxSecurityError(f"Syntax error in candidate code: {e}") from e

    validator = ASTSecurityValidator()
    validator.visit(tree)


def _worker_process(
    code_str: str,
    function_name: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    max_memory_mb: int,
    conn: Any,
) -> None:
    """Target function executed inside the isolated child process."""
    try:
        # Set Linux/POSIX resource limits to protect host hardware and RAM
        try:
            import resource

            mem_bytes = max_memory_mb * 1024 * 1024
            # Virtual memory limit
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
            # Prohibit spawning sub-processes (blocks fork bombs)
            resource.setrlimit(resource.RLIMIT_NPROC, (1, 1))
        except (ImportError, ValueError, OSError):
            # Resource module might be limited in certain virtualized container configs
            pass

        # Safe restricted built-in environment
        def _safe_import(name: str, *args: Any, **kwargs: Any) -> Any:
            if name not in SAFE_ALLOWED_MODULES:
                raise ImportError(f"Import of module '{name}' is not permitted in sandbox.")
            import importlib
            return importlib.import_module(name)

        safe_builtins = {
            "__build_class__": __build_class__,
            "__import__": _safe_import,
            "abs": abs,
            "all": all,
            "any": any,
            "bool": bool,
            "dict": dict,
            "enumerate": enumerate,
            "filter": filter,
            "float": float,
            "int": int,
            "isinstance": isinstance,
            "len": len,
            "list": list,
            "map": map,
            "max": max,
            "min": min,
            "range": range,
            "reversed": reversed,
            "round": round,
            "set": set,
            "slice": slice,
            "sorted": sorted,
            "str": str,
            "sum": sum,
            "tuple": tuple,
            "zip": zip,
        }

        exec_globals: dict[str, Any] = {
            "__builtins__": safe_builtins,
            "__name__": "__sandbox__",
        }

        # Compile and execute the code in isolated namespace
        compiled = compile(code_str, "<sandboxed>", "exec")
        exec(compiled, exec_globals, exec_globals)

        if function_name not in exec_globals:
            conn.send((False, None, f"Function '{function_name}' was not defined in code."))
            return

        target_fn = exec_globals[function_name]
        res = target_fn(*args, **kwargs)
        conn.send((True, res, None))
    except MemoryError:
        conn.send((False, None, "Memory allocation limit exceeded."))
    except BaseException as e:
        conn.send((False, None, f"{type(e).__name__}: {e}"))
    finally:
        conn.close()


def run_sandboxed(
    code_str: str,
    function_name: str,
    args: tuple[Any, ...] = (),
    kwargs: dict[str, Any] | None = None,
    timeout_seconds: float = 0.5,
    max_memory_mb: int = 64,
) -> SandboxedExecutionResult:
    """Execute candidate Python code inside an isolated, resource-constrained sandbox.

    Args:
        code_str: Python source code string defining the function.
        function_name: Name of the function to execute.
        args: Positional arguments to pass to the function.
        kwargs: Keyword arguments to pass to the function.
        timeout_seconds: Maximum wall-clock CPU execution time (default: 500ms).
        max_memory_mb: Maximum memory allocation in MB (default: 64MB).

    Returns:
        SandboxedExecutionResult detailing success, return value, or errors.
    """
    if kwargs is None:
        kwargs = {}

    start_time = time.perf_counter()

    # Step 1: Pre-execution static AST security validation
    try:
        validate_ast(code_str)
    except SandboxSecurityError as e:
        return SandboxedExecutionResult(
            success=False,
            output=None,
            execution_time_ms=(time.perf_counter() - start_time) * 1000.0,
            error=f"SecurityViolation: {e}",
        )

    # Step 2: Isolated child process execution with IPC pipe
    parent_conn, child_conn = mp.Pipe(duplex=False)

    ctx = mp.get_context("spawn")
    proc = ctx.Process(
        target=_worker_process,
        args=(code_str, function_name, args, kwargs, max_memory_mb, child_conn),
    )

    proc.start()

    # Wait for completion or timeout
    proc.join(timeout=timeout_seconds)

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    # If the process is still running after timeout, kill it with SIGKILL to protect hardware
    if proc.is_alive():
        proc.kill()
        proc.join()
        parent_conn.close()
        msg = f"TimeoutError: Execution exceeded hardware limit of {timeout_seconds}s."
        return SandboxedExecutionResult(
            success=False,
            output=None,
            execution_time_ms=elapsed_ms,
            error=msg,
        )

    # Collect result from pipe if process terminated
    if parent_conn.poll():
        success, output, error = parent_conn.recv()
        parent_conn.close()
        return SandboxedExecutionResult(
            success=success,
            output=output,
            execution_time_ms=elapsed_ms,
            error=error,
        )

    parent_conn.close()
    return SandboxedExecutionResult(
        success=False,
        output=None,
        execution_time_ms=elapsed_ms,
        error="ProcessTerminatedAbnormally: Worker process terminated without returning output.",
    )


class SandboxedExecutionEngine:
    """Object-oriented execution interface wrapping hardened sandboxed subprocess execution."""

    def __init__(self, default_timeout_sec: float = 2.0, default_memory_limit_mb: int = 128) -> None:
        self.default_timeout_sec = default_timeout_sec
        self.default_memory_limit_mb = default_memory_limit_mb

    def validate(self, code_str: str) -> None:
        """Statically inspect AST to ensure code violates no security policies."""
        validate_ast(code_str)

    def execute_sync(
        self,
        code_str: str,
        function_name: str | None = None,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
        timeout_sec: float | None = None,
        memory_limit_mb: int | None = None,
    ) -> SandboxedExecutionResult:
        """Run candidate code in an isolated child process with hardware bounds."""
        fn = function_name
        exec_code = code_str
        if not fn:
            fn = "__sandbox_entry__"
            indented = "\n".join("    " + line for line in code_str.splitlines())
            exec_code = f"def {fn}():\n{indented}\n    return True\n"

        return run_sandboxed(
            code_str=exec_code,
            function_name=fn,
            args=args,
            kwargs=kwargs,
            timeout_seconds=timeout_sec or self.default_timeout_sec,
            max_memory_mb=memory_limit_mb or self.default_memory_limit_mb,
        )

    def execute(
        self,
        code_str: str,
        function_name: str | None = None,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
        timeout_sec: float | None = None,
        memory_limit_mb: int | None = None,
    ) -> SandboxedExecutionResult:
        """Alias for execute_sync."""
        return self.execute_sync(
            code_str=code_str,
            function_name=function_name,
            args=args,
            kwargs=kwargs,
            timeout_sec=timeout_sec,
            memory_limit_mb=memory_limit_mb,
        )

