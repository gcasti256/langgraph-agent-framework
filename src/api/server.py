"""FastAPI server — REST + WebSocket endpoints for running agent workflows."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, AsyncGenerator

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from src import __version__
from src.agents import CodeAgent, PlannerAgent, ResearchAgent, SupervisorAgent
from src.api.models import (
    HealthResponse,
    RunWorkflowRequest,
    StepDetail,
    WorkflowHistoryEntry,
    WorkflowRunResponse,
    WorkflowStatus,
    WorkflowType,
)
from src.framework.orchestrator import MultiAgentOrchestrator
from src.framework.state import TaskStatus
from src.tools.builtin import (
    CodeExecutionTool,
    FileReadTool,
    FileWriteTool,
    WebSearchTool,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# In-memory workflow history (swap for a DB in production)
# ---------------------------------------------------------------------------
_workflow_history: list[WorkflowHistoryEntry] = []


def _build_orchestrator() -> MultiAgentOrchestrator:
    """Create and wire up the default multi-agent orchestrator."""
    orchestrator = MultiAgentOrchestrator()
    orchestrator.add_agent(SupervisorAgent())
    orchestrator.add_agent(PlannerAgent())
    orchestrator.add_agent(ResearchAgent())
    orchestrator.add_agent(CodeAgent())
    return orchestrator


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    logger.info("LangGraph Agent Framework v%s starting", __version__)
    yield
    logger.info("Shutting down")


def create_app() -> FastAPI:
    """Factory for the FastAPI application."""
    application = FastAPI(
        title="LangGraph Agent Framework",
        description="Production-grade multi-agent orchestration API",
        version=__version__,
        lifespan=_lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    _register_routes(application)
    return application


def _register_routes(application: FastAPI) -> None:
    """Mount all API routes."""

    @application.get("/health", response_model=HealthResponse)
    async def health_check() -> HealthResponse:
        """Health check with capability listing."""
        return HealthResponse(
            version=__version__,
            agents=["supervisor", "planner", "researcher", "coder"],
            tools=["web_search", "read_file", "write_file", "execute_code"],
        )

    @application.post("/api/workflows/run", response_model=WorkflowRunResponse)
    async def run_workflow(request: RunWorkflowRequest) -> WorkflowRunResponse:
        """Execute a multi-agent workflow synchronously."""
        run_id = uuid.uuid4().hex[:12]
        thread_id = request.thread_id or uuid.uuid4().hex[:12]
        start = time.monotonic()

        orchestrator = _build_orchestrator()
        entry_point = _resolve_entry_point(request.workflow_type)

        try:
            result = await orchestrator.run(
                task=request.task,
                entry_point=entry_point,
                thread_id=thread_id,
            )

            duration_ms = int((time.monotonic() - start) * 1000)
            status = WorkflowStatus.COMPLETED

            # Build step details from task results
            task_results = result.get("task_results", [])
            steps = [
                StepDetail(
                    agent=tr.get("agent", "unknown"),
                    output=tr.get("output", ""),
                    status=tr.get("status", "completed"),
                )
                for tr in task_results
            ]

            final_output = result.get("final_output", "")
            if not final_output and task_results:
                final_output = task_results[-1].get("output", "")

        except Exception as exc:
            logger.exception("Workflow failed: %s", exc)
            duration_ms = int((time.monotonic() - start) * 1000)
            status = WorkflowStatus.FAILED
            steps = []
            final_output = f"Workflow error: {exc}"

        # Record in history
        _workflow_history.append(
            WorkflowHistoryEntry(
                run_id=run_id,
                thread_id=thread_id,
                task=request.task,
                workflow_type=request.workflow_type,
                status=status,
                created_at=datetime.now(timezone.utc),
                duration_ms=duration_ms,
                agent_count=len(steps),
            )
        )

        return WorkflowRunResponse(
            run_id=run_id,
            thread_id=thread_id,
            status=status,
            result=final_output,
            steps=steps,
            duration_ms=duration_ms,
        )

    @application.get("/api/workflows/history", response_model=list[WorkflowHistoryEntry])
    async def workflow_history(limit: int = 20) -> list[WorkflowHistoryEntry]:
        """Return recent workflow runs."""
        return _workflow_history[-limit:]

    @application.websocket("/ws/workflow")
    async def workflow_stream(websocket: WebSocket) -> None:
        """WebSocket endpoint for streaming workflow execution.

        Client sends: ``{"task": "...", "workflow_type": "..."}``
        Server streams: ``{"event": "step", "agent": "...", "output": "..."}``
        """
        await websocket.accept()
        try:
            data = await websocket.receive_json()
            task = data.get("task", "")
            wf_type = WorkflowType(data.get("workflow_type", "custom"))

            orchestrator = _build_orchestrator()
            entry_point = _resolve_entry_point(wf_type)

            await websocket.send_json({"event": "start", "task": task})

            async for event in orchestrator.stream(
                task=task, entry_point=entry_point
            ):
                # Each event is a dict keyed by node name
                for node_name, state_update in event.items():
                    if isinstance(state_update, dict):
                        messages = state_update.get("messages", [])
                        for msg in messages:
                            content = getattr(msg, "content", str(msg))
                            await websocket.send_json({
                                "event": "step",
                                "agent": node_name,
                                "output": content,
                            })

            await websocket.send_json({"event": "complete"})
        except WebSocketDisconnect:
            logger.info("WebSocket client disconnected")
        except Exception as exc:
            logger.exception("WebSocket error: %s", exc)
            try:
                await websocket.send_json({"event": "error", "message": str(exc)})
            except Exception:
                pass


def _resolve_entry_point(workflow_type: WorkflowType) -> str:
    """Map workflow type to the starting agent."""
    mapping = {
        WorkflowType.RESEARCH: "researcher",
        WorkflowType.CODE_REVIEW: "coder",
        WorkflowType.DATA_ANALYSIS: "planner",
        WorkflowType.CUSTOM: "supervisor",
    }
    return mapping.get(workflow_type, "supervisor")


# Default app instance
app = create_app()


def main() -> None:
    """CLI entry point — start the Uvicorn server."""
    import uvicorn

    from src.framework.config import settings

    uvicorn.run(
        "src.api.server:app",
        host=settings.host,
        port=settings.port,
        reload=False,
    )


if __name__ == "__main__":
    main()
