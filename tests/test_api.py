"""Tests for the FastAPI server."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api.server import create_app


@pytest.fixture
def client() -> TestClient:
    app = create_app()
    return TestClient(app)


class TestHealthEndpoint:
    def test_health_returns_200(self, client: TestClient) -> None:
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "agents" in data
        assert "tools" in data

    def test_health_lists_agents(self, client: TestClient) -> None:
        data = client.get("/health").json()
        assert "supervisor" in data["agents"]
        assert "researcher" in data["agents"]

    def test_health_lists_tools(self, client: TestClient) -> None:
        data = client.get("/health").json()
        assert "web_search" in data["tools"]


class TestWorkflowHistory:
    def test_empty_history(self, client: TestClient) -> None:
        response = client.get("/api/workflows/history")
        assert response.status_code == 200
        assert isinstance(response.json(), list)
