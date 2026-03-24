"""Tests for the exception hierarchy."""

from __future__ import annotations

import pytest

from src.framework.exceptions import (
    AgentError,
    AgentTimeoutError,
    CheckpointError,
    FrameworkError,
    OrchestratorError,
    ToolExecutionError,
    ToolValidationError,
)


class TestExceptionHierarchy:
    def test_framework_error_is_base(self) -> None:
        assert issubclass(AgentError, FrameworkError)
        assert issubclass(OrchestratorError, FrameworkError)
        assert issubclass(ToolExecutionError, FrameworkError)
        assert issubclass(CheckpointError, FrameworkError)

    def test_agent_timeout_inherits_agent_error(self) -> None:
        assert issubclass(AgentTimeoutError, AgentError)

    def test_framework_error_context(self) -> None:
        err = FrameworkError("test", context={"key": "value"})
        assert str(err) == "test"
        assert err.context == {"key": "value"}

    def test_tool_execution_error_has_tool_name(self) -> None:
        err = ToolExecutionError("fail", tool_name="web_search")
        assert err.tool_name == "web_search"

    def test_tool_validation_error_has_details(self) -> None:
        err = ToolValidationError(
            "bad input",
            tool_name="search",
            validation_errors=[{"field": "query", "msg": "required"}],
        )
        assert err.tool_name == "search"
        assert len(err.validation_errors) == 1
