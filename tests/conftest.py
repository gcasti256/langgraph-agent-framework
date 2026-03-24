"""Shared fixtures for the test suite."""

from __future__ import annotations

import pytest

from src.agents import CodeAgent, PlannerAgent, ResearchAgent, SupervisorAgent
from src.framework.orchestrator import MultiAgentOrchestrator
from src.tools.registry import ToolRegistry


@pytest.fixture
def research_agent() -> ResearchAgent:
    return ResearchAgent()


@pytest.fixture
def code_agent() -> CodeAgent:
    return CodeAgent()


@pytest.fixture
def planner_agent() -> PlannerAgent:
    return PlannerAgent()


@pytest.fixture
def supervisor_agent() -> SupervisorAgent:
    return SupervisorAgent()


@pytest.fixture
def orchestrator() -> MultiAgentOrchestrator:
    orch = MultiAgentOrchestrator(enable_checkpointing=True)
    orch.add_agent(SupervisorAgent())
    orch.add_agent(PlannerAgent())
    orch.add_agent(ResearchAgent())
    orch.add_agent(CodeAgent())
    return orch


@pytest.fixture
def tool_registry() -> ToolRegistry:
    return ToolRegistry()
