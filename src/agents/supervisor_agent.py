"""SupervisorAgent — top-level router and workflow coordinator.

The supervisor is the entry point for multi-agent workflows. It analyzes the
incoming task, determines which agent should handle it (or whether to invoke
the planner for complex tasks), and monitors progress across the workflow.
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import AIMessage

from src.framework.base import BaseAgent
from src.framework.state import AgentState, TaskStatus

logger = logging.getLogger(__name__)


class SupervisorAgent(BaseAgent):
    """Top-level routing agent that delegates to specialists."""

    def __init__(
        self,
        agent_capabilities: dict[str, str] | None = None,
        max_steps: int = 25,
    ) -> None:
        super().__init__(max_steps=max_steps)
        self.agent_capabilities = agent_capabilities or {
            "planner": "Complex tasks requiring decomposition into multiple steps",
            "researcher": "Information gathering, web search, summarization",
            "coder": "Code generation, review, execution, debugging",
        }

    @property
    def name(self) -> str:
        return "supervisor"

    @property
    def system_prompt(self) -> str:
        caps = "\n".join(
            f"- **{name}**: {desc}" for name, desc in self.agent_capabilities.items()
        )
        return (
            "You are the supervisor agent coordinating a team of specialists.\n"
            "Your responsibilities:\n"
            "1. Analyze incoming tasks and determine the best routing\n"
            "2. Delegate to the appropriate specialist agent\n"
            "3. Monitor progress and handle failures\n"
            "4. Synthesize results into a final response\n\n"
            f"Available agents:\n{caps}\n\n"
            "For complex tasks, route to the planner first. For simple, "
            "focused tasks, route directly to the relevant specialist."
        )

    async def process(self, state: AgentState) -> AgentState:
        """Route the task or synthesize final results."""
        task = state.get("task", "")
        task_results = state.get("task_results", [])
        plan = state.get("plan", [])

        # If we have results, check if the workflow is complete
        if task_results:
            return await self._synthesize_results(state)

        # Otherwise, route the task
        target_agent = self._route_task(task)
        logger.info("Supervisor routing '%s' → '%s'", task[:50], target_agent)

        routing_message = (
            f"## Task Routing\n\n"
            f"**Task**: {task}\n"
            f"**Routed to**: {target_agent}\n"
            f"**Rationale**: {self._routing_rationale(task, target_agent)}"
        )

        return {
            "messages": [AIMessage(content=routing_message, name=self.name)],
            "current_agent": target_agent,
            "status": TaskStatus.IN_PROGRESS,
        }

    def _route_task(self, task: str) -> str:
        """Determine which agent should handle this task.

        Uses keyword heuristics — in production, an LLM call would classify
        the task against agent capability descriptions.
        """
        words = set(task.lower().split())

        # Complex multi-step tasks go to the planner
        complexity_phrases = ["and then", "step by step"]
        complexity_words = {"multiple", "plan", "first", "finally", "workflow"}
        if any(p in task.lower() for p in complexity_phrases) or words & complexity_words:
            return "planner"

        # Research-focused tasks
        research_words = {"research", "search", "find", "summarize", "compare", "investigate"}
        if words & research_words:
            return "researcher"

        # Code-focused tasks
        code_words = {"code", "implement", "build", "debug", "fix", "develop"}
        code_phrases = ["review code", "write function", "create class"]
        if words & code_words or any(p in task.lower() for p in code_phrases):
            return "coder"

        # Default to planner for unclassified tasks
        return "planner"

    def _routing_rationale(self, task: str, target: str) -> str:
        """Explain why the task was routed to this agent."""
        rationales = {
            "planner": "Task appears complex and benefits from structured decomposition.",
            "researcher": "Task is research-oriented and requires information gathering.",
            "coder": "Task is code-focused and requires implementation expertise.",
        }
        return rationales.get(target, "Best match for the task requirements.")

    async def _synthesize_results(self, state: AgentState) -> AgentState:
        """Combine results from all agents into a final response."""
        task_results = state.get("task_results", [])
        task = state.get("task", "")

        sections = [f"## Final Report: {task}\n"]
        for result in task_results:
            agent = result.get("agent", "unknown")
            output = result.get("output", "")
            sections.append(f"### {agent.title()} Agent Output\n{output}\n")

        sections.append("---\n*Workflow completed successfully.*")
        final_output = "\n".join(sections)

        return {
            "messages": [AIMessage(content=final_output, name=self.name)],
            "status": TaskStatus.COMPLETED,
            "final_output": final_output,
        }
