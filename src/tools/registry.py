"""Global tool registry for discovery and retrieval."""

from __future__ import annotations

import logging
from typing import Sequence

from langchain_core.tools import BaseTool

logger = logging.getLogger(__name__)


class ToolRegistry:
    """Central registry for framework tools.

    Allows tools to be registered once and retrieved by name or tag,
    making it easy to compose agent toolkits dynamically.
    """

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}
        self._tags: dict[str, set[str]] = {}  # tool_name -> tags

    def register(self, tool: BaseTool, tags: Sequence[str] = ()) -> None:
        """Register a tool, optionally with discovery tags."""
        self._tools[tool.name] = tool
        self._tags[tool.name] = set(tags)
        logger.debug("Registered tool '%s' with tags %s", tool.name, tags)

    def get(self, name: str) -> BaseTool | None:
        """Retrieve a tool by exact name."""
        return self._tools.get(name)

    def get_by_tags(self, *tags: str) -> list[BaseTool]:
        """Return all tools that have ALL of the given tags."""
        tag_set = set(tags)
        return [
            self._tools[name]
            for name, tool_tags in self._tags.items()
            if tag_set.issubset(tool_tags)
        ]

    def list_tools(self) -> list[BaseTool]:
        """Return all registered tools."""
        return list(self._tools.values())

    @property
    def tool_names(self) -> list[str]:
        return list(self._tools)

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools
