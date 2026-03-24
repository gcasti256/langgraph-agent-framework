"""Tests for the MultiAgentOrchestrator."""

from __future__ import annotations

import pytest

from src.agents import CodeAgent, PlannerAgent, ResearchAgent, SupervisorAgent
from src.framework.base import BaseAgent
from src.framework.exceptions import OrchestratorError
from src.framework.orchestrator import MultiAgentOrchestrator
from src.framework.state import AgentState, TaskStatus


class TestOrchestratorRegistration:
    def test_add_agent(self) -> None:
        orch = MultiAgentOrchestrator(enable_checkpointing=False)
        orch.add_agent(ResearchAgent())
        assert "researcher" in orch.agent_names

    def test_duplicate_agent_raises(self) -> None:
        orch = MultiAgentOrchestrator(enable_checkpointing=False)
        orch.add_agent(ResearchAgent())
        with pytest.raises(OrchestratorError, match="already registered"):
            orch.add_agent(ResearchAgent())

    def test_get_agent(self) -> None:
        orch = MultiAgentOrchestrator(enable_checkpointing=False)
        orch.add_agent(CodeAgent())
        agent = orch.get_agent("coder")
        assert agent.name == "coder"

    def test_get_missing_agent_raises(self) -> None:
        orch = MultiAgentOrchestrator(enable_checkpointing=False)
        with pytest.raises(OrchestratorError, match="not found"):
            orch.get_agent("nonexistent")


class TestOrchestratorCompilation:
    def test_compile_with_valid_entry(self, orchestrator: MultiAgentOrchestrator) -> None:
        graph = orchestrator.compile(entry_point="supervisor")
        assert graph is not None

    def test_compile_invalid_entry_raises(self) -> None:
        orch = MultiAgentOrchestrator(enable_checkpointing=False)
        orch.add_agent(ResearchAgent())
        with pytest.raises(OrchestratorError, match="Entry point"):
            orch.compile(entry_point="nonexistent")


class TestOrchestratorExecution:
    @pytest.mark.asyncio
    async def test_simple_workflow(self) -> None:
        """Run a single-agent workflow end-to-end."""
        orch = MultiAgentOrchestrator(enable_checkpointing=True)
        orch.add_agent(ResearchAgent())

        result = await orch.run(
            task="Research Python async patterns",
            entry_point="researcher",
            thread_id="test-simple",
        )

        assert result["status"] == TaskStatus.COMPLETED
        assert len(result.get("task_results", [])) > 0

    @pytest.mark.asyncio
    async def test_human_approval_node(self) -> None:
        state: AgentState = {
            "requires_approval": True,
            "approval_message": "Please approve this action",
            "messages": [],
            "status": TaskStatus.AWAITING_APPROVAL,
        }
        result = await MultiAgentOrchestrator.human_approval_node(state)
        assert result["requires_approval"] is False
        assert result["status"] == TaskStatus.IN_PROGRESS
