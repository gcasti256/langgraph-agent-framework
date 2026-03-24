"""Tests for the BaseAgent abstract class."""

from __future__ import annotations

import pytest
from langchain_core.messages import SystemMessage

from src.framework.base import BaseAgent
from src.framework.exceptions import AgentTimeoutError
from src.framework.state import AgentState, TaskStatus
from src.tools.builtin import WebSearchTool


class ConcreteAgent(BaseAgent):
    """Minimal concrete implementation for testing."""

    @property
    def name(self) -> str:
        return "test_agent"

    @property
    def system_prompt(self) -> str:
        return "You are a test agent."

    async def process(self, state: AgentState) -> AgentState:
        return self.create_response("test output", status=TaskStatus.COMPLETED)


class TestBaseAgent:
    def test_name_and_prompt(self) -> None:
        agent = ConcreteAgent()
        assert agent.name == "test_agent"
        assert "test agent" in agent.system_prompt.lower()

    def test_register_tool(self) -> None:
        agent = ConcreteAgent()
        assert len(agent.tools) == 0
        agent.register_tool(WebSearchTool)
        assert len(agent.tools) == 1
        assert agent.tools[0].name == "web_search"

    def test_register_tools_bulk(self) -> None:
        agent = ConcreteAgent()
        agent.register_tools([WebSearchTool])
        assert len(agent.tools) == 1

    def test_build_system_message(self) -> None:
        agent = ConcreteAgent()
        msg = agent.build_system_message()
        assert isinstance(msg, SystemMessage)
        assert "test agent" in msg.content.lower()

    def test_create_response(self) -> None:
        agent = ConcreteAgent()
        delta = agent.create_response(
            "hello",
            status=TaskStatus.COMPLETED,
            task_results=[{"agent": "test", "output": "done"}],
        )
        assert delta["status"] == TaskStatus.COMPLETED
        assert len(delta["messages"]) == 1
        assert len(delta["task_results"]) == 1

    @pytest.mark.asyncio
    async def test_call_increments_step(self) -> None:
        agent = ConcreteAgent()
        state: AgentState = {"step_count": 0, "messages": [], "task": "test"}
        result = await agent(state)
        assert result["step_count"] == 1
        assert result["current_agent"] == "test_agent"

    @pytest.mark.asyncio
    async def test_call_raises_on_max_steps(self) -> None:
        agent = ConcreteAgent(max_steps=5)
        state: AgentState = {"step_count": 5, "messages": [], "task": "test"}
        with pytest.raises(AgentTimeoutError, match="exceeded"):
            await agent(state)

    def test_repr(self) -> None:
        agent = ConcreteAgent()
        assert "ConcreteAgent" in repr(agent)
        assert "test_agent" in repr(agent)
