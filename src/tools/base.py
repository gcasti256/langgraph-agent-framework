"""Tool decorator and base types for the framework's tool system.

The ``@tool`` decorator converts a plain async function into a LangChain-compatible
``StructuredTool`` with automatic Pydantic input validation derived from type hints.
"""

from __future__ import annotations

import functools
import inspect
import logging
from typing import Any, Callable, TypeVar

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, create_model

from src.framework.exceptions import ToolExecutionError, ToolValidationError

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])


def _build_input_model(fn: Callable[..., Any], name: str) -> type[BaseModel]:
    """Dynamically build a Pydantic model from a function's type annotations."""
    sig = inspect.signature(fn)
    fields: dict[str, Any] = {}
    for param_name, param in sig.parameters.items():
        if param_name in ("self", "cls"):
            continue
        annotation = param.annotation if param.annotation != inspect.Parameter.empty else Any
        default = param.default if param.default != inspect.Parameter.empty else ...
        fields[param_name] = (annotation, default)
    return create_model(f"{name}Input", **fields)


def tool(
    name: str | None = None,
    description: str | None = None,
) -> Callable[[F], StructuredTool]:
    """Decorator that converts an async function into a validated StructuredTool.

    Usage::

        @tool(name="search_web", description="Search the web for information")
        async def search_web(query: str, max_results: int = 5) -> str:
            ...
    """

    def decorator(fn: F) -> StructuredTool:
        tool_name = name or fn.__name__
        tool_desc = description or fn.__doc__ or f"Tool: {tool_name}"
        input_model = _build_input_model(fn, tool_name)

        @functools.wraps(fn)
        async def wrapper(**kwargs: Any) -> str:
            # Validate inputs via Pydantic
            try:
                validated = input_model(**kwargs)
            except Exception as exc:
                raise ToolValidationError(
                    f"Input validation failed for tool '{tool_name}': {exc}",
                    tool_name=tool_name,
                ) from exc

            # Execute
            try:
                result = await fn(**validated.model_dump())
                return str(result)
            except ToolExecutionError:
                raise
            except Exception as exc:
                raise ToolExecutionError(
                    f"Tool '{tool_name}' failed: {exc}",
                    tool_name=tool_name,
                ) from exc

        return StructuredTool(
            name=tool_name,
            description=tool_desc,
            func=None,  # sync fallback not needed
            coroutine=wrapper,
            args_schema=input_model,
        )

    return decorator  # type: ignore[return-value]
