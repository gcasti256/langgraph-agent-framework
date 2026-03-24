"""Pydantic request/response models for the REST API."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class WorkflowType(str, Enum):
    """Available workflow presets."""

    RESEARCH = "research"
    CODE_REVIEW = "code_review"
    DATA_ANALYSIS = "data_analysis"
    CUSTOM = "custom"


class RunWorkflowRequest(BaseModel):
    """Request body to start a new workflow."""

    task: str = Field(description="The task or question to process")
    workflow_type: WorkflowType = Field(
        default=WorkflowType.CUSTOM,
        description="Preset workflow type for routing",
    )
    thread_id: str | None = Field(
        default=None,
        description="Thread ID for checkpoint resumption. Auto-generated if omitted.",
    )
    config: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional configuration overrides",
    )


class WorkflowStatus(str, Enum):
    """Lifecycle states for a workflow run."""

    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class WorkflowRunResponse(BaseModel):
    """Response after a workflow completes."""

    run_id: str
    thread_id: str
    status: WorkflowStatus
    result: str
    steps: list[StepDetail]
    duration_ms: int


class StepDetail(BaseModel):
    """Detail for a single workflow step."""

    agent: str
    output: str
    status: str
    timestamp: datetime = Field(default_factory=datetime.now)


# Rebuild WorkflowRunResponse since StepDetail was defined after it
WorkflowRunResponse.model_rebuild()


class WorkflowHistoryEntry(BaseModel):
    """Summary of a past workflow run."""

    run_id: str
    thread_id: str
    task: str
    workflow_type: WorkflowType
    status: WorkflowStatus
    created_at: datetime
    duration_ms: int
    agent_count: int


class HealthResponse(BaseModel):
    """API health check response."""

    status: str = "healthy"
    version: str
    agents: list[str]
    tools: list[str]
