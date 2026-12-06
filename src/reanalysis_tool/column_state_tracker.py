"""Static column-state tracker for pandas DataFrame code.

Tracks column additions and removals through common pandas operations
to detect references to columns that don't exist at that point in the code.
"""
from __future__ import annotations

import ast
import re
from typing import Any


class ColumnState:
    """Tracks known DataFrame columns at each point in the code."""

    def __init__(self, initial_columns: set[str]):
        self.initial_columns = set(initial_columns)
        self.known_columns: set[str] = set(initial_columns)
        self.dropped_columns: set[str] = set()
        self.issues: list[str] = []

    def add_columns(self, cols: list[str], line: int, context: str = "") -> None:
        """Record newly created columns."""
        for col in cols:
            if col not in self.known_columns:
                self.known_columns.add(col)

    def drop_columns(self, cols: list[str], line: int, context: str = "") -> None:
        """Record dropped columns."""
        for col in cols:
            if col in self.known_columns:
                self.known_columns.discard(col)
                self.dropped_columns.add(col)

    def check_columns(self, cols: list[str], line: int, context: str = "") -> None:
        """Check if referenced columns are known at this point."""
        for col in cols:
            if col not in self.known_columns and col not in self.initial_columns:
                self.issues.append(
                    f"Line {line}: column '{col}' referenced in {context} "
                    f"is not known at this point. "
                    f"Known columns: {sorted(self.known_columns)}. "
                    f"Previously dropped: {sorted(self.dropped_columns)}."
                )


def _extract_column_names(node: ast.AST) -> list[str]:
    """Extract column names from AST nodes like string literals."""
    cols: list[str] = []
    for child in ast.walk(node):
        if isinstance(child, ast.Constant) and isinstance(child.value, str):
            cols.append(child.value)
        # Python < 3.8 compatibility
        elif isinstance(child, ast.Str):
            cols.append(child.s)
    return cols


def _check_assignment(node: ast.Assign, state: ColumnState) -> None:
    """Track column assignments like df['col'] = ..."""
    for target in node.targets:
        if isinstance(target, ast.Subscript):
            if isinstance(target.slice, ast.Constant) and isinstance(target.slice.value, str):
                col = target.slice.value
                state.add_columns([col], target.lineno, "assignment")
            elif isinstance(target.slice, ast.Index) and isinstance(getattr(target.slice, 'value', None), ast.Constant):
                col = target.slice.value.value
                state.add_columns([col], target.lineno, "assignment")


def _check_call(node: ast.Call, state: ColumnState) -> None:
    """Track column operations like rename, assign, drop, get_dummies, etc."""
    func = node.func
    if not isinstance(func, ast.Attribute):
        return

    attr = func.attr

    # df.rename(columns={'old': 'new'})
    if attr == "rename":
        for kw in node.keywords:
            if kw.arg == "columns" and isinstance(kw.value, ast.Dict):
                new_cols = [v.value for v in kw.value.values if isinstance(v, ast.Constant) and isinstance(v.value, str)]
                state.add_columns(new_cols, node.lineno, "rename")

    # df.assign(col=...)
    elif attr == "assign":
        for kw in node.keywords:
            if kw.arg:
                state.add_columns([kw.arg], node.lineno, "assign")

    # df.drop(columns=[...])
    elif attr == "drop":
        for kw in node.keywords:
            if kw.arg == "columns" and isinstance(kw.value, (ast.List, ast.Tuple)):
                cols = _extract_column_names(kw.value)
                state.drop_columns(cols, node.lineno, "drop")

    # df[['col1', 'col2']] — column selection (drops all others)
    elif attr == "__getitem__" or (isinstance(func.value, ast.Name) and isinstance(node.func, ast.Attribute)):
        pass  # Handled in the assignment check

    # pd.get_dummies(df, columns=[...])
    elif attr == "get_dummies":
        for kw in node.keywords:
            if kw.arg == "columns" and isinstance(kw.value, (ast.List, ast.Tuple)):
                cols = _extract_column_names(kw.value)
                state.check_columns(cols, node.lineno, "get_dummies")

    # reset_index(drop=True)
    elif attr == "reset_index":
        drop = False
        for kw in node.keywords:
            if kw.arg == "drop" and isinstance(kw.value, ast.Constant):
                drop = bool(kw.value.value)
        if drop:
            # Check if this is likely after a groupby
            state.drop_columns(list(state.known_columns), node.lineno, "reset_index(drop=True)")


def _check_subscript(node: ast.Subscript, state: ColumnState) -> None:
    """Check df['col'] or df[['col1', 'col2']] references."""
    if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
        # df['col'] assignment or access
        pass  # Assignments are handled separately
    elif isinstance(node.slice, (ast.List, ast.Tuple)):
        # df[['col1', 'col2']]
        cols = _extract_column_names(node.slice)
        # Only check if this looks like a column selection (not a dict access)
        if isinstance(node.value, ast.Name):
            state.check_columns(cols, node.lineno, "column selection")


def scan_code(code: str, initial_columns: list[str]) -> list[str]:
    """Scan generated code for column-state issues.

    Args:
        code: The generated Python code
        initial_columns: List of column names in the raw data

    Returns:
        List of issue descriptions. Empty list means no issues found.
    """
    state = ColumnState(set(initial_columns))

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ["Code has syntax errors and cannot be scanned for column state."]

    for node in ast.walk(tree):
        # Track assignments: df['col'] = ...
        if isinstance(node, ast.Assign):
            _check_assignment(node, state)

        # Track function calls: rename, assign, drop, get_dummies, reset_index
        if isinstance(node, ast.Call):
            _check_call(node, state)

        # Track subscript access: df[['col1', 'col2']]
        if isinstance(node, ast.Subscript):
            _check_subscript(node, state)

    return state.issues
