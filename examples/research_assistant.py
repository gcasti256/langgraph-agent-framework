"""Example: Research Assistant Workflow

Multi-step research pipeline:
  User question → Planner decomposes → Researcher gathers → Coder formats → Supervisor synthesizes

Usage:
    python -m examples.research_assistant
"""

from __future__ import annotations

import asyncio
import logging

from src.agents import PlannerAgent, ResearchAgent, SupervisorAgent
from src.framework.orchestrator import MultiAgentOrchestrator

logging.basicConfig(level=logging.INFO, format="%(name)s | %(message)s")


async def run_research_workflow(topic: str) -> str:
    """Execute a full research workflow and return the report."""
    orchestrator = MultiAgentOrchestrator()
    orchestrator.add_agent(SupervisorAgent())
    orchestrator.add_agent(PlannerAgent(available_agents=["researcher"]))
    orchestrator.add_agent(ResearchAgent())

    result = await orchestrator.run(
        task=f"Research and summarize: {topic}",
        entry_point="supervisor",
        thread_id="research-demo",
    )

    return result.get("final_output", "No output generated.")


async def main() -> None:
    topic = "How do multi-agent LLM systems compare to single-agent approaches?"
    print(f"\n{'='*60}")
    print(f"Research Assistant — Topic: {topic}")
    print(f"{'='*60}\n")

    report = await run_research_workflow(topic)
    print(report)


if __name__ == "__main__":
    asyncio.run(main())
