"""BaseAgent — abstract foundation for all agents in the framework.

Every agent is a callable LangGraph node. Subclasses define their system prompt,
register tools, and implement ``process`` to transform state. The base class
handles tool binding, message construction, and step-limit enforcement.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Sequence

from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.tools import BaseTool

from src.framework.exceptions import AgentTimeoutError
from src.framework.state import AgentState, TaskStatus

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """Abstract base for framework agents.

    Subclasses must implement:
        - ``name`` property
        - ``system_prompt`` property
        - ``process(state)`` async method
    """

    def __init__(self, max_steps: int = 25) -> None:
        self._tools: list[BaseTool] = []
        self.max_steps = max_steps

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier for this agent."""

    @property
    @abstractmethod
    def system_prompt(self) -> str:
        """System prompt injected at the start of the agent's context."""

    @abstractmethod
    async def process(self, state: AgentState) -> AgentState:
        """Core logic — receives current state, returns state delta."""

    # ------------------------------------------------------------------
    # Tool management
    # ------------------------------------------------------------------

    def register_tool(self, tool: BaseTool) -> None:
        """Add a tool to this agent's toolkit."""
        self._tools.append(tool)

    def register_tools(self, tools: Sequence[BaseTool]) -> None:
        """Bulk-register multiple tools."""
        self._tools.extend(tools)

    @property
    def tools(self) -> list[BaseTool]:
        """Currently registered tools."""
        return list(self._tools)

    # ------------------------------------------------------------------
    # LangGraph node interface
    # ------------------------------------------------------------------

    async def __call__(self, state: AgentState) -> AgentState:
        """Entry point when LangGraph invokes this node."""
        step = state.get("step_count", 0)
        if step >= self.max_steps:
            raise AgentTimeoutError(
                f"Agent '{self.name}' exceeded {self.max_steps} steps",
                context={"agent": self.name, "steps": step},
            )

        logger.info("Agent '%s' executing (step %d)", self.name, step)
        result = await self.process(state)
        result["step_count"] = 1  # reducer will add to existing
        result["current_agent"] = self.name
        return result

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def build_system_message(self) -> SystemMessage:
        """Construct the system message for this agent."""
        return SystemMessage(content=self.system_prompt)

    def create_response(
        self,
        content: str,
        *,
        status: TaskStatus = TaskStatus.IN_PROGRESS,
        task_results: list[dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AgentState:
        """Convenience factory for building a state-update dict."""
        delta: AgentState = {
            "messages": [AIMessage(content=content, name=self.name)],
            "status": status,
        }
        if task_results:
            delta["task_results"] = task_results
        if metadata:
            delta["metadata"] = metadata
        return delta

    def __repr__(self) -> str:
        return f"<{type(self).__name__} name={self.name!r} tools={len(self._tools)}>"
