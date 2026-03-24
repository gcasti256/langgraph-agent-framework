"""Example: Code Review Workflow

Automated code review pipeline:
  PR description → CodeAgent analyzes → CodeAgent reviews → Supervisor compiles report

Usage:
    python -m examples.code_reviewer
"""

from __future__ import annotations

import asyncio
import logging

from src.agents import CodeAgent, SupervisorAgent
from src.framework.orchestrator import MultiAgentOrchestrator

logging.basicConfig(level=logging.INFO, format="%(name)s | %(message)s")


async def run_code_review(description: str) -> str:
    """Execute a code review workflow."""
    orchestrator = MultiAgentOrchestrator()
    orchestrator.add_agent(SupervisorAgent())
    orchestrator.add_agent(CodeAgent())

    result = await orchestrator.run(
        task=f"Review code: {description}",
        entry_point="coder",
        thread_id="code-review-demo",
    )

    return result.get("final_output", result.get("task_results", [{}])[-1].get("output", ""))


async def main() -> None:
    description = (
        "Review the authentication middleware for security issues. "
        "Check for SQL injection, XSS, and improper session handling."
    )
    print(f"\n{'='*60}")
    print(f"Code Reviewer — Task: {description[:60]}...")
    print(f"{'='*60}\n")

    report = await run_code_review(description)
    print(report)


if __name__ == "__main__":
    asyncio.run(main())
