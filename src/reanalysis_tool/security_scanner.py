"""AST-based security scanner for generated analysis code."""
from __future__ import annotations

import ast


class SecurityError(Exception):
    """Raised when generated code contains dangerous operations."""


_DANGEROUS_IMPORTS = {
    "subprocess", "os", "socket", "requests", "urllib",
    "http", "ftplib", "telnetlib", "smtplib", "ctypes",
    "code", "codeop", "compile", "exec", "eval",
}

_DANGEROUS_CALLS = {
    "exec", "eval", "__import__", "compile",
    "open", "input", "breakpoint",
}

_DANGEROUS_ATTR_CALLS = {
    ("os", "system"), ("os", "spawn"), ("os", "exec"), ("os", "execv"),
    ("subprocess",), ("socket",), ("requests",), ("urllib",),
    ("http",), ("ftplib",), ("telnetlib",), ("smtplib",),
}


def _is_dangerous_name(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return node.id in _DANGEROUS_CALLS
    if isinstance(node, ast.Attribute):
        return _is_dangerous_name(node.value)
    return False


def _check_call(node: ast.Call) -> list[str]:
    issues = []
    func = node.func

    if isinstance(func, ast.Name):
        if func.id in {"exec", "eval", "__import__", "compile", "open", "breakpoint"}:
            issues.append(f"Dangerous call: {func.id}()")
    elif isinstance(func, ast.Attribute):
        # subprocess.run, os.system, etc.
        attr_parts = []
        n = func
        while isinstance(n, ast.Attribute):
            attr_parts.append(n.attr)
            n = n.value
        if isinstance(n, ast.Name):
            attr_parts.append(n.id)
        attr_parts.reverse()

        if tuple(attr_parts) in _DANGEROUS_ATTR_CALLS:
            issues.append(f"Dangerous call: {'.'.join(attr_parts)}()")
        elif len(attr_parts) >= 2 and attr_parts[0] in _DANGEROUS_IMPORTS:
            issues.append(f"Potentially dangerous call: {'.'.join(attr_parts)}()")

    return issues


def _check_import(node: ast.AST) -> list[str]:
    issues = []
    if isinstance(node, ast.Import):
        for alias in node.names:
            top = alias.name.split(".")[0]
            if top in _DANGEROUS_IMPORTS:
                issues.append(f"Dangerous import: {alias.name}")
    elif isinstance(node, ast.ImportFrom) and node.module:
        top = node.module.split(".")[0]
        if top in _DANGEROUS_IMPORTS:
            issues.append(f"Dangerous import: from {node.module}")
    return issues


def scan(code: str) -> list[str]:
    """Scan generated code for dangerous operations.

    Returns a list of issue descriptions. Empty list means the code is clean.
    """
    issues: list[str] = []

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ["Code has syntax errors and cannot be scanned."]

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            issues.extend(_check_call(node))
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            issues.extend(_check_import(node))

    return issues
