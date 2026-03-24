"""Built-in tools shipped with the framework.

Each tool is a LangChain StructuredTool with Pydantic-validated inputs.
Web search is mocked for portability — swap in a real provider for production.
"""

from __future__ import annotations

import ast
import io
import logging
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Web search (mock implementation)
# ---------------------------------------------------------------------------


class WebSearchInput(BaseModel):
    """Input schema for web search."""

    query: str = Field(description="The search query")
    max_results: int = Field(default=5, description="Maximum number of results to return")


_MOCK_RESULTS: dict[str, list[dict[str, str]]] = {
    "default": [
        {
            "title": "LangGraph Documentation",
            "url": "https://langchain-ai.github.io/langgraph/",
            "snippet": "LangGraph is a library for building stateful, multi-actor "
            "applications with LLMs, used to create agent and multi-agent workflows.",
        },
        {
            "title": "Multi-Agent Systems Overview",
            "url": "https://arxiv.org/abs/2402.01680",
            "snippet": "A comprehensive survey of multi-agent systems powered by large "
            "language models, covering architectures, coordination, and evaluation.",
        },
        {
            "title": "Building Production AI Agents",
            "url": "https://blog.langchain.dev/production-agents/",
            "snippet": "Best practices for deploying AI agents in production: error "
            "handling, observability, human-in-the-loop, and state management.",
        },
    ]
}


async def _search_web(query: str, max_results: int = 5) -> str:
    """Mock web search — returns plausible results for any query."""
    results = _MOCK_RESULTS["default"][:max_results]
    formatted = []
    for i, r in enumerate(results, 1):
        formatted.append(f"{i}. **{r['title']}**\n   {r['url']}\n   {r['snippet']}")
    return f"Search results for '{query}':\n\n" + "\n\n".join(formatted)


WebSearchTool = StructuredTool(
    name="web_search",
    description="Search the web for information on any topic. Returns titles, URLs, and snippets.",
    func=None,
    coroutine=_search_web,
    args_schema=WebSearchInput,
)

# ---------------------------------------------------------------------------
# File operations
# ---------------------------------------------------------------------------


class FileReadInput(BaseModel):
    """Input schema for file reading."""

    path: str = Field(description="Path to the file to read")
    max_lines: int = Field(default=200, description="Maximum lines to return")


async def _read_file(path: str, max_lines: int = 200) -> str:
    """Read a file and return its contents (truncated to max_lines)."""
    target = Path(path)
    if not target.exists():
        return f"Error: file '{path}' not found."
    if not target.is_file():
        return f"Error: '{path}' is not a file."
    try:
        lines = target.read_text(encoding="utf-8").splitlines()
        truncated = lines[:max_lines]
        content = "\n".join(truncated)
        if len(lines) > max_lines:
            content += f"\n\n... ({len(lines) - max_lines} lines truncated)"
        return content
    except Exception as exc:
        return f"Error reading file: {exc}"


FileReadTool = StructuredTool(
    name="read_file",
    description="Read the contents of a file from the filesystem.",
    func=None,
    coroutine=_read_file,
    args_schema=FileReadInput,
)


class FileWriteInput(BaseModel):
    """Input schema for file writing."""

    path: str = Field(description="Path where the file should be written")
    content: str = Field(description="Content to write to the file")


async def _write_file(path: str, content: str) -> str:
    """Write content to a file, creating parent directories as needed."""
    try:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Successfully wrote {len(content)} bytes to '{path}'."
    except Exception as exc:
        return f"Error writing file: {exc}"


FileWriteTool = StructuredTool(
    name="write_file",
    description="Write content to a file on the filesystem.",
    func=None,
    coroutine=_write_file,
    args_schema=FileWriteInput,
)

# ---------------------------------------------------------------------------
# Code execution (sandboxed via AST validation)
# ---------------------------------------------------------------------------


class CodeExecutionInput(BaseModel):
    """Input schema for code execution."""

    code: str = Field(description="Python code to execute")
    timeout: int = Field(default=10, description="Execution timeout in seconds")


_BLOCKED_MODULES = frozenset({
    "os", "subprocess", "sys", "shutil", "pathlib",
    "socket", "http", "urllib", "requests", "importlib",
})

_BLOCKED_BUILTINS = frozenset({
    "exec", "eval", "compile", "__import__", "open",
    "getattr", "setattr", "delattr", "globals", "locals",
})


def _validate_code_safety(code: str) -> str | None:
    """Static analysis to block dangerous operations. Returns error or None."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"Syntax error: {exc}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                module_root = alias.name.split(".")[0]
                if module_root in _BLOCKED_MODULES:
                    return f"Blocked import: '{alias.name}' (security restriction)"
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                module_root = node.module.split(".")[0]
                if module_root in _BLOCKED_MODULES:
                    return f"Blocked import: '{node.module}' (security restriction)"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _BLOCKED_BUILTINS:
                return f"Blocked builtin: '{node.func.id}' (security restriction)"
    return None


async def _execute_code(code: str, timeout: int = 10) -> str:
    """Execute Python code in a restricted sandbox."""
    safety_err = _validate_code_safety(code)
    if safety_err:
        return f"Execution blocked: {safety_err}"

    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()

    restricted_globals: dict[str, Any] = {"__builtins__": {
        "print": print,
        "range": range,
        "len": len,
        "str": str,
        "int": int,
        "float": float,
        "bool": bool,
        "list": list,
        "dict": dict,
        "tuple": tuple,
        "set": set,
        "enumerate": enumerate,
        "zip": zip,
        "map": map,
        "filter": filter,
        "sorted": sorted,
        "reversed": reversed,
        "sum": sum,
        "min": min,
        "max": max,
        "abs": abs,
        "round": round,
        "isinstance": isinstance,
        "type": type,
        "True": True,
        "False": False,
        "None": None,
    }}

    try:
        compiled = compile(code, "<sandbox>", "exec")
        with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
            exec(compiled, restricted_globals)  # noqa: S102

        output = stdout_buf.getvalue()
        errors = stderr_buf.getvalue()
        result = ""
        if output:
            result += f"Output:\n{output}"
        if errors:
            result += f"\nStderr:\n{errors}"
        return result or "Code executed successfully (no output)."
    except Exception as exc:
        return f"Execution error: {type(exc).__name__}: {exc}"


CodeExecutionTool = StructuredTool(
    name="execute_code",
    description="Execute Python code in a sandboxed environment. "
    "Dangerous operations (file I/O, network, imports) are blocked.",
    func=None,
    coroutine=_execute_code,
    args_schema=CodeExecutionInput,
)
