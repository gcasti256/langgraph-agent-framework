"""Multi-agent orchestrator built on LangGraph's StateGraph.

The orchestrator wires agents as graph nodes, adds conditional routing edges
based on the ``current_agent`` field, and optionally inserts human-in-the-loop
approval gates. The compiled graph supports streaming, checkpointing, and replay.
"""

from __future__ import annotations

import logging
from typing import Any, Literal

from langgraph.graph import END, StateGraph

from src.framework.base import BaseAgent
from src.framework.checkpoint import CheckpointManager
from src.framework.exceptions import OrchestratorError
from src.framework.state import AgentState, TaskStatus

logger = logging.getLogger(__name__)


def _should_continue(state: AgentState) -> str:
    """Default routing function — checks status and approval gates."""
    if state.get("requires_approval"):
        return "human_approval"
    status = state.get("status", TaskStatus.IN_PROGRESS)
    if status in (TaskStatus.COMPLETED, TaskStatus.FAILED):
        return END
    return state.get("current_agent", END)


class MultiAgentOrchestrator:
    """Compiles a set of agents into a LangGraph StateGraph with routing.

    Usage::

        orchestrator = MultiAgentOrchestrator()
        orchestrator.add_agent(supervisor)
        orchestrator.add_agent(researcher)
        orchestrator.add_agent(coder)
        graph = orchestrator.compile(entry_point="supervisor")
        result = await graph.ainvoke(initial_state)
    """

    def __init__(self, enable_checkpointing: bool = True) -> None:
        self._agents: dict[str, BaseAgent] = {}
        self._checkpoint_mgr = CheckpointManager() if enable_checkpointing else None

    # ------------------------------------------------------------------
    # Agent registration
    # ------------------------------------------------------------------

    def add_agent(self, agent: BaseAgent) -> None:
        """Register an agent as a graph node."""
        if agent.name in self._agents:
            raise OrchestratorError(
                f"Agent '{agent.name}' already registered",
                context={"existing_agents": list(self._agents)},
            )
        self._agents[agent.name] = agent
        logger.info("Registered agent '%s'", agent.name)

    def get_agent(self, name: str) -> BaseAgent:
        """Retrieve a registered agent by name."""
        if name not in self._agents:
            raise OrchestratorError(
                f"Agent '{name}' not found",
                context={"available": list(self._agents)},
            )
        return self._agents[name]

    @property
    def agent_names(self) -> list[str]:
        return list(self._agents)

    # ------------------------------------------------------------------
    # Human-in-the-loop
    # ------------------------------------------------------------------

    @staticmethod
    async def human_approval_node(state: AgentState) -> AgentState:
        """Pause point for human review.

        In production this would block on an external signal (webhook, UI button).
        For the framework, we auto-approve and log the gate.
        """
        logger.info(
            "Human approval requested: %s", state.get("approval_message", "(no message)")
        )
        return {
            "requires_approval": False,
            "status": TaskStatus.IN_PROGRESS,
            "messages": [],
        }

    # ------------------------------------------------------------------
    # Graph compilation
    # ------------------------------------------------------------------

    def compile(
        self,
        entry_point: str,
        router: Any | None = None,
    ) -> Any:
        """Build and compile the LangGraph StateGraph.

        Args:
            entry_point: Name of the agent node to start execution.
            router: Optional custom routing function ``(state) -> node_name | END``.
                    Defaults to ``_should_continue``.

        Returns:
            Compiled LangGraph ``CompiledGraph`` ready for invoke/ainvoke/stream.
        """
        if entry_point not in self._agents:
            raise OrchestratorError(
                f"Entry point '{entry_point}' not in registered agents",
                context={"available": list(self._agents)},
            )

        route_fn = router or _should_continue
        builder = StateGraph(AgentState)

        # Add agent nodes
        for name, agent in self._agents.items():
            builder.add_node(name, agent)

        # Add human approval gate
        builder.add_node("human_approval", self.human_approval_node)

        # Build routing destinations
        destinations: dict[str, str] = {name: name for name in self._agents}
        destinations["human_approval"] = "human_approval"
        destinations[END] = END

        # Wire conditional edges from every agent node
        for name in self._agents:
            builder.add_conditional_edges(name, route_fn, destinations)

        # Human approval routes back to the current agent
        builder.add_conditional_edges("human_approval", route_fn, destinations)

        builder.set_entry_point(entry_point)

        # Compile with optional checkpointer
        compile_kwargs: dict[str, Any] = {}
        if self._checkpoint_mgr:
            compile_kwargs["checkpointer"] = self._checkpoint_mgr.saver

        return builder.compile(**compile_kwargs)

    # ------------------------------------------------------------------
    # Convenience runners
    # ------------------------------------------------------------------

    async def run(
        self,
        task: str,
        *,
        entry_point: str,
        thread_id: str = "default",
        config: dict[str, Any] | None = None,
    ) -> AgentState:
        """Compile and execute a workflow end-to-end.

        Args:
            task: The user's request.
            entry_point: Starting agent node.
            thread_id: Checkpoint thread for resumption.
            config: Additional LangGraph config overrides.

        Returns:
            Final ``AgentState`` after the graph reaches ``END``.
        """
        graph = self.compile(entry_point=entry_point)

        initial_state: AgentState = {
            "messages": [],
            "task": task,
            "current_agent": entry_point,
            "status": TaskStatus.PENDING,
            "step_count": 0,
            "plan": [],
            "task_results": [],
            "requires_approval": False,
            "approval_message": "",
            "final_output": "",
            "metadata": {},
        }

        run_config = {"configurable": {"thread_id": thread_id}}
        if config:
            run_config.update(config)

        result = await graph.ainvoke(initial_state, config=run_config)
        return result  # type: ignore[return-value]

    async def stream(
        self,
        task: str,
        *,
        entry_point: str,
        thread_id: str = "default",
    ) -> Any:
        """Compile and stream a workflow, yielding state updates."""
        graph = self.compile(entry_point=entry_point)

        initial_state: AgentState = {
            "messages": [],
            "task": task,
            "current_agent": entry_point,
            "status": TaskStatus.PENDING,
            "step_count": 0,
            "plan": [],
            "task_results": [],
            "requires_approval": False,
            "approval_message": "",
            "final_output": "",
            "metadata": {},
        }

        run_config = {"configurable": {"thread_id": thread_id}}

        async for event in graph.astream(initial_state, config=run_config):
            yield event
