"""Tests for the hardened execution sandbox and AST security validator."""

import pytest

from genesis.core.sandbox import SandboxSecurityError, run_sandboxed, validate_ast


def test_safe_function_execution() -> None:
    code = """
def transform(seq):
    return [x * 2 for x in reversed(seq)]
"""
    result = run_sandboxed(code, "transform", args=([1, 2, 3],))
    assert result.success is True
    assert result.output == [6, 4, 2]
    assert result.error is None


def test_blocks_os_import() -> None:
    code = """
import os
def attack():
    os.system('ls')
"""
    with pytest.raises(SandboxSecurityError, match="Importing modules is forbidden"):
        validate_ast(code)

    result = run_sandboxed(code, "attack")
    assert result.success is False
    assert "SecurityViolation" in str(result.error)


def test_blocks_from_import() -> None:
    code = """
from subprocess import Popen
def attack():
    Popen('echo hacked')
"""
    with pytest.raises(SandboxSecurityError, match="Importing modules is forbidden"):
        validate_ast(code)

    result = run_sandboxed(code, "attack")
    assert result.success is False
    assert "SecurityViolation" in str(result.error)


def test_blocks_file_open() -> None:
    code = """
def attack():
    f = open('secret.txt', 'w')
    f.write('data')
"""
    with pytest.raises(SandboxSecurityError, match="forbidden builtin function 'open'"):
        validate_ast(code)

    result = run_sandboxed(code, "attack")
    assert result.success is False
    assert "SecurityViolation" in str(result.error)


def test_blocks_eval_exec() -> None:
    code = """
def attack():
    eval("__import__('os').system('ls')")
"""
    with pytest.raises(SandboxSecurityError, match="forbidden builtin function 'eval'"):
        validate_ast(code)

    result = run_sandboxed(code, "attack")
    assert result.success is False


def test_blocks_python_sandbox_escapes() -> None:
    code = """
def attack():
    classes = ().__class__.__subclasses__()
    return classes
"""
    with pytest.raises(SandboxSecurityError, match="Accessing private/reflective attribute"):
        validate_ast(code)

    result = run_sandboxed(code, "attack")
    assert result.success is False


def test_hardware_protection_terminates_infinite_loop() -> None:
    # An infinite loop attempting to burn CPU cores
    code = """
def spin():
    while True:
        pass
"""
    result = run_sandboxed(code, "spin", timeout_seconds=0.2)
    assert result.success is False
    assert "TimeoutError: Execution exceeded hardware limit" in str(result.error)


def test_runtime_exception_handled_safely() -> None:
    code = """
def divide_by_zero():
    return 10 / 0
"""
    result = run_sandboxed(code, "divide_by_zero")
    assert result.success is False
    assert "ZeroDivisionError" in str(result.error)
