"""Tests for the built-in agents."""

from __future__ import annotations

import pytest

from src.agents import CodeAgent, PlannerAgent, ResearchAgent, SupervisorAgent
from src.framework.state import AgentState, TaskStatus


def _make_state(**overrides: object) -> AgentState:
    """Build a minimal valid state for testing."""
    base: AgentState = {
        "messages": [],
        "task": "test task",
        "current_agent": "test",
        "status": TaskStatus.PENDING,
        "step_count": 0,
        "plan": [],
        "task_results": [],
        "requires_approval": False,
        "approval_message": "",
        "final_output": "",
        "metadata": {},
    }
    base.update(overrides)  # type: ignore[typeddict-item]
    return base


class TestResearchAgent:
    def test_properties(self, research_agent: ResearchAgent) -> None:
        assert research_agent.name == "researcher"
        assert "research" in research_agent.system_prompt.lower()
        assert len(research_agent.tools) == 1

    @pytest.mark.asyncio
    async def test_process_returns_results(self, research_agent: ResearchAgent) -> None:
        state = _make_state(task="Research LangGraph architecture")
        result = await research_agent.process(state)
        assert result["status"] == TaskStatus.COMPLETED
        assert len(result["task_results"]) == 1
        assert "Research Summary" in result["messages"][0].content


class TestCodeAgent:
    def test_properties(self, code_agent: CodeAgent) -> None:
        assert code_agent.name == "coder"
        assert len(code_agent.tools) == 3

    @pytest.mark.asyncio
    async def test_generate_code(self, code_agent: CodeAgent) -> None:
        state = _make_state(task="Implement a binary search function")
        result = await code_agent.process(state)
        assert result["status"] == TaskStatus.COMPLETED
        assert result["task_results"][0]["type"] == "generation"

    @pytest.mark.asyncio
    async def test_review_code(self, code_agent: CodeAgent) -> None:
        state = _make_state(task="Review the authentication module")
        result = await code_agent.process(state)
        assert result["status"] == TaskStatus.COMPLETED
        assert result["task_results"][0]["type"] == "review"
        assert "APPROVED" in result["messages"][0].content


class TestPlannerAgent:
    def test_properties(self, planner_agent: PlannerAgent) -> None:
        assert planner_agent.name == "planner"
        assert "planning" in planner_agent.system_prompt.lower()

    @pytest.mark.asyncio
    async def test_creates_plan(self, planner_agent: PlannerAgent) -> None:
        state = _make_state(task="Research and implement a caching layer")
        result = await planner_agent.process(state)
        assert "plan" in result
        assert len(result["plan"]) >= 2
        assert result["status"] == TaskStatus.IN_PROGRESS

    @pytest.mark.asyncio
    async def test_plan_has_ordered_steps(self, planner_agent: PlannerAgent) -> None:
        state = _make_state(task="Build a REST API")
        result = await planner_agent.process(state)
        orders = [step["order"] for step in result["plan"]]
        assert orders == sorted(orders)


class TestSupervisorAgent:
    def test_properties(self, supervisor_agent: SupervisorAgent) -> None:
        assert supervisor_agent.name == "supervisor"

    @pytest.mark.asyncio
    async def test_routes_research_task(self, supervisor_agent: SupervisorAgent) -> None:
        state = _make_state(task="Research the latest trends in AI safety")
        result = await supervisor_agent.process(state)
        assert result["current_agent"] == "researcher"

    @pytest.mark.asyncio
    async def test_routes_code_task(self, supervisor_agent: SupervisorAgent) -> None:
        state = _make_state(task="Debug the authentication code module")
        result = await supervisor_agent.process(state)
        assert result["current_agent"] == "coder"

    @pytest.mark.asyncio
    async def test_routes_complex_to_planner(self, supervisor_agent: SupervisorAgent) -> None:
        state = _make_state(
            task="First research the options, then implement the best one, and finally test it"
        )
        result = await supervisor_agent.process(state)
        assert result["current_agent"] == "planner"

    @pytest.mark.asyncio
    async def test_synthesizes_results(self, supervisor_agent: SupervisorAgent) -> None:
        state = _make_state(
            task="Test task",
            task_results=[
                {"agent": "researcher", "output": "Found X"},
                {"agent": "coder", "output": "Built Y"},
            ],
        )
        result = await supervisor_agent.process(state)
        assert result["status"] == TaskStatus.COMPLETED
        assert "Final Report" in result["final_output"]
