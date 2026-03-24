"""Example: Data Analysis Workflow

Multi-agent data pipeline:
  Query → Planner decomposes → Researcher gathers context → Coder analyzes → Supervisor reports

Usage:
    python -m examples.data_analyst
"""

from __future__ import annotations

import asyncio
import logging

from src.agents import CodeAgent, PlannerAgent, ResearchAgent, SupervisorAgent
from src.framework.orchestrator import MultiAgentOrchestrator

logging.basicConfig(level=logging.INFO, format="%(name)s | %(message)s")


async def run_data_analysis(question: str) -> str:
    """Execute a full data analysis workflow."""
    orchestrator = MultiAgentOrchestrator()
    orchestrator.add_agent(SupervisorAgent())
    orchestrator.add_agent(PlannerAgent(available_agents=["researcher", "coder"]))
    orchestrator.add_agent(ResearchAgent())
    orchestrator.add_agent(CodeAgent())

    result = await orchestrator.run(
        task=f"Analyze and report: {question}",
        entry_point="supervisor",
        thread_id="data-analysis-demo",
    )

    return result.get("final_output", "No output generated.")


async def main() -> None:
    question = (
        "Compare the performance characteristics of Python async frameworks "
        "(FastAPI, Starlette, aiohttp) for high-throughput API workloads"
    )
    print(f"\n{'='*60}")
    print(f"Data Analyst — Question: {question[:55]}...")
    print(f"{'='*60}\n")

    report = await run_data_analysis(question)
    print(report)


if __name__ == "__main__":
    asyncio.run(main())
