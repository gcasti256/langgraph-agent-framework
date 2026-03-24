"""PlannerAgent — task decomposition and delegation.

Takes a high-level objective and breaks it into a structured plan with
ordered steps, each assigned to the most appropriate agent. The planner
considers dependencies between steps and resource requirements.
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import AIMessage

from src.framework.base import BaseAgent
from src.framework.state import AgentState, TaskStatus

logger = logging.getLogger(__name__)


class PlannerAgent(BaseAgent):
    """Agent specialized in task decomposition and workflow planning."""

    def __init__(
        self,
        available_agents: list[str] | None = None,
        max_steps: int = 25,
    ) -> None:
        super().__init__(max_steps=max_steps)
        self.available_agents = available_agents or ["researcher", "coder"]

    @property
    def name(self) -> str:
        return "planner"

    @property
    def system_prompt(self) -> str:
        agents_str = ", ".join(self.available_agents)
        return (
            "You are a planning specialist. Your role is to:\n"
            "1. Analyze complex tasks and break them into ordered sub-tasks\n"
            "2. Assign each sub-task to the most appropriate agent\n"
            "3. Identify dependencies between sub-tasks\n"
            "4. Estimate complexity and flag tasks needing human review\n\n"
            f"Available agents: {agents_str}\n\n"
            "Output a structured plan with clear assignments and ordering."
        )

    async def process(self, state: AgentState) -> AgentState:
        """Decompose the task into a structured plan."""
        task = state.get("task", "")
        logger.info("Planning task: %s", task)

        plan = self._decompose_task(task)
        plan_summary = self._format_plan(plan)

        return {
            "messages": [AIMessage(content=plan_summary, name=self.name)],
            "plan": plan,
            "status": TaskStatus.IN_PROGRESS,
            "current_agent": self._determine_first_agent(plan),
        }

    def _decompose_task(self, task: str) -> list[dict[str, Any]]:
        """Break a task into ordered steps with agent assignments.

        In a production system this would use an LLM to analyze the task.
        Here we use heuristic decomposition to demonstrate the pattern.
        """
        steps: list[dict[str, Any]] = []

        # Heuristic: research-heavy tasks start with research
        needs_research = any(
            kw in task.lower()
            for kw in ["research", "analyze", "investigate", "compare", "study", "find"]
        )
        needs_code = any(
            kw in task.lower()
            for kw in ["code", "implement", "build", "create", "develop", "write", "fix"]
        )

        step_order = 0

        if needs_research or not needs_code:
            step_order += 1
            steps.append({
                "order": step_order,
                "agent": "researcher",
                "task": f"Research background information for: {task}",
                "status": "pending",
                "depends_on": [],
            })

        if needs_code or not needs_research:
            step_order += 1
            steps.append({
                "order": step_order,
                "agent": "coder",
                "task": f"Implement solution for: {task}",
                "status": "pending",
                "depends_on": [s["order"] for s in steps],
            })

        # Always end with a review step
        step_order += 1
        steps.append({
            "order": step_order,
            "agent": "coder",
            "task": f"Review and validate the complete solution for: {task}",
            "status": "pending",
            "depends_on": [step_order - 1],
        })

        return steps

    def _format_plan(self, plan: list[dict[str, Any]]) -> str:
        """Render the plan as a readable summary."""
        lines = ["## Execution Plan\n"]
        for step in plan:
            deps = step["depends_on"]
            dep_str = f" (depends on: {deps})" if deps else ""
            lines.append(
                f"{step['order']}. **[{step['agent']}]** {step['task']}{dep_str}"
            )
        return "\n".join(lines)

    def _determine_first_agent(self, plan: list[dict[str, Any]]) -> str:
        """Return the agent assigned to the first plan step."""
        if plan:
            return plan[0]["agent"]
        return self.available_agents[0] if self.available_agents else "researcher"
