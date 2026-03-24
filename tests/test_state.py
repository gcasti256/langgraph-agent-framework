"""Tests for the state schema and reducers."""

from __future__ import annotations

from src.framework.state import AgentState, MessageEntry, TaskStatus, _merge_task_results


class TestTaskStatus:
    def test_status_values(self) -> None:
        assert TaskStatus.PENDING == "pending"
        assert TaskStatus.IN_PROGRESS == "in_progress"
        assert TaskStatus.COMPLETED == "completed"
        assert TaskStatus.FAILED == "failed"
        assert TaskStatus.AWAITING_APPROVAL == "awaiting_approval"

    def test_status_is_string(self) -> None:
        assert isinstance(TaskStatus.PENDING, str)


class TestMessageEntry:
    def test_create_message(self) -> None:
        msg = MessageEntry(sender="agent_a", recipient="agent_b", content="hello")
        assert msg.sender == "agent_a"
        assert msg.recipient == "agent_b"
        assert msg.content == "hello"
        assert msg.id  # auto-generated
        assert msg.timestamp  # auto-generated

    def test_message_with_metadata(self) -> None:
        msg = MessageEntry(
            sender="a", recipient="b", content="test", metadata={"priority": "high"}
        )
        assert msg.metadata["priority"] == "high"


class TestMergeTaskResults:
    def test_merge_empty(self) -> None:
        assert _merge_task_results([], []) == []

    def test_merge_appends(self) -> None:
        existing = [{"agent": "a", "output": "1"}]
        new = [{"agent": "b", "output": "2"}]
        result = _merge_task_results(existing, new)
        assert len(result) == 2
        assert result[0]["agent"] == "a"
        assert result[1]["agent"] == "b"

    def test_merge_preserves_order(self) -> None:
        items = [{"i": i} for i in range(5)]
        merged = _merge_task_results(items[:3], items[3:])
        assert [m["i"] for m in merged] == [0, 1, 2, 3, 4]
