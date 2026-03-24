"""Custom exception hierarchy for the agent framework."""

from __future__ import annotations


class FrameworkError(Exception):
    """Base exception for all framework errors."""

    def __init__(self, message: str, *, context: dict[str, object] | None = None) -> None:
        super().__init__(message)
        self.context = context or {}


class AgentError(FrameworkError):
    """Raised when an agent encounters an unrecoverable error during execution."""


class AgentTimeoutError(AgentError):
    """Raised when an agent exceeds its maximum step limit."""


class OrchestratorError(FrameworkError):
    """Raised when the multi-agent orchestrator fails to route or coordinate."""


class ToolExecutionError(FrameworkError):
    """Raised when a tool invocation fails at runtime."""

    def __init__(
        self,
        message: str,
        *,
        tool_name: str,
        context: dict[str, object] | None = None,
    ) -> None:
        super().__init__(message, context=context)
        self.tool_name = tool_name


class ToolValidationError(FrameworkError):
    """Raised when tool input or output fails Pydantic validation."""

    def __init__(
        self,
        message: str,
        *,
        tool_name: str,
        validation_errors: list[dict[str, object]] | None = None,
    ) -> None:
        super().__init__(message)
        self.tool_name = tool_name
        self.validation_errors = validation_errors or []


class CheckpointError(FrameworkError):
    """Raised when state persistence (save/load) fails."""
