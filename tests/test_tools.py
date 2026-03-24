"""Tests for the tool system: decorator, built-ins, registry."""

from __future__ import annotations

import pytest

from src.tools.base import tool
from src.tools.builtin import (
    CodeExecutionTool,
    FileReadTool,
    FileWriteTool,
    WebSearchTool,
    _validate_code_safety,
)
from src.tools.registry import ToolRegistry


class TestToolDecorator:
    def test_creates_structured_tool(self) -> None:
        @tool(name="greet", description="Say hello")
        async def greet(name: str) -> str:
            return f"Hello, {name}!"

        assert greet.name == "greet"
        assert "Say hello" in greet.description

    @pytest.mark.asyncio
    async def test_tool_execution(self) -> None:
        @tool(name="add", description="Add two numbers")
        async def add(a: int, b: int) -> str:
            return str(a + b)

        result = await add.ainvoke({"a": 2, "b": 3})
        assert "5" in result


class TestWebSearchTool:
    @pytest.mark.asyncio
    async def test_returns_results(self) -> None:
        result = await WebSearchTool.ainvoke({"query": "LangGraph tutorial"})
        assert "Search results" in result
        assert "LangGraph" in result

    @pytest.mark.asyncio
    async def test_respects_max_results(self) -> None:
        result = await WebSearchTool.ainvoke({"query": "test", "max_results": 1})
        assert "1." in result


class TestFileTools:
    @pytest.mark.asyncio
    async def test_read_nonexistent_file(self) -> None:
        result = await FileReadTool.ainvoke({"path": "/nonexistent/file.txt"})
        assert "Error" in result or "not found" in result

    @pytest.mark.asyncio
    async def test_write_and_read(self, tmp_path: object) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as td:
            fpath = str(Path(td) / "test.txt")
            write_result = await FileWriteTool.ainvoke(
                {"path": fpath, "content": "hello world"}
            )
            assert "Successfully wrote" in write_result

            read_result = await FileReadTool.ainvoke({"path": fpath})
            assert "hello world" in read_result


class TestCodeExecutionTool:
    @pytest.mark.asyncio
    async def test_simple_execution(self) -> None:
        result = await CodeExecutionTool.ainvoke({"code": "print(2 + 2)"})
        assert "4" in result

    @pytest.mark.asyncio
    async def test_blocks_dangerous_imports(self) -> None:
        result = await CodeExecutionTool.ainvoke({"code": "import os"})
        assert "Blocked" in result

    @pytest.mark.asyncio
    async def test_blocks_subprocess(self) -> None:
        result = await CodeExecutionTool.ainvoke({"code": "import subprocess"})
        assert "Blocked" in result

    @pytest.mark.asyncio
    async def test_blocks_eval(self) -> None:
        result = await CodeExecutionTool.ainvoke({"code": "eval('1+1')"})
        assert "Blocked" in result


class TestCodeSafetyValidator:
    def test_safe_code_passes(self) -> None:
        assert _validate_code_safety("x = 1 + 2\nprint(x)") is None

    def test_import_os_blocked(self) -> None:
        result = _validate_code_safety("import os")
        assert result is not None
        assert "Blocked" in result

    def test_from_import_blocked(self) -> None:
        result = _validate_code_safety("from subprocess import run")
        assert result is not None

    def test_syntax_error_caught(self) -> None:
        result = _validate_code_safety("def foo(:")
        assert result is not None
        assert "Syntax" in result


class TestToolRegistry:
    def test_register_and_get(self) -> None:
        registry = ToolRegistry()
        registry.register(WebSearchTool, tags=["search", "web"])
        assert registry.get("web_search") is not None
        assert "web_search" in registry

    def test_get_by_tags(self) -> None:
        registry = ToolRegistry()
        registry.register(WebSearchTool, tags=["search", "web"])
        registry.register(FileReadTool, tags=["file", "read"])
        results = registry.get_by_tags("search")
        assert len(results) == 1
        assert results[0].name == "web_search"

    def test_list_tools(self) -> None:
        registry = ToolRegistry()
        registry.register(WebSearchTool)
        registry.register(FileReadTool)
        assert len(registry.list_tools()) == 2

    def test_len_and_contains(self) -> None:
        registry = ToolRegistry()
        assert len(registry) == 0
        registry.register(WebSearchTool)
        assert len(registry) == 1
        assert "web_search" in registry
        assert "nonexistent" not in registry
