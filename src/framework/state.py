"""Shared state schema for LangGraph agent workflows.

The AgentState TypedDict is the single source of truth passed through every
node in the graph. LangGraph merges updates via annotated reducers — the
``messages`` field uses add_messages so each node can append without overwriting.
"""

from __future__ import annotations

import operator
from datetime import datetime, timezone
from enum import Enum
from typing import Annotated, Any, TypedDict
from uuid import uuid4

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


class TaskStatus(str, Enum):
    """Lifecycle states for a delegated task."""

    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    AWAITING_APPROVAL = "awaiting_approval"


class MessageEntry(BaseModel):
    """Structured message for inter-agent communication."""

    id: str = Field(default_factory=lambda: uuid4().hex[:12])
    sender: str
    recipient: str
    content: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict[str, Any] = Field(default_factory=dict)


def _merge_task_results(
    existing: list[dict[str, Any]],
    new: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Reducer: append new task results to existing list."""
    return existing + new


class AgentState(TypedDict, total=False):
    """Graph-wide state flowing through every LangGraph node.

    Annotated fields use LangGraph reducers so each node only needs to return
    the *delta* — the framework handles merging.
    """

    # LLM conversation — add_messages appends and deduplicates by message ID
    messages: Annotated[list[AnyMessage], add_messages]

    # Which agent is currently active
    current_agent: str

    # The original user request driving this workflow
    task: str

    # Structured plan produced by the PlannerAgent
    plan: list[dict[str, Any]]

    # Accumulated results from completed sub-tasks
    task_results: Annotated[list[dict[str, Any]], _merge_task_results]

    # Lifecycle status
    status: TaskStatus

    # Iteration counter for loop-guard
    step_count: Annotated[int, operator.add]

    # Human-in-the-loop approval flag
    requires_approval: bool
    approval_message: str

    # Final output assembled by the last node
    final_output: str

    # Arbitrary metadata passed between nodes
    metadata: dict[str, Any]
