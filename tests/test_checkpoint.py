"""Tests for the checkpoint manager."""

from __future__ import annotations

import pytest

from src.framework.checkpoint import CheckpointManager, create_memory_checkpointer, get_checkpoint_dir


class TestCheckpointManager:
    def test_saver_is_created(self) -> None:
        mgr = CheckpointManager()
        assert mgr.saver is not None

    @pytest.mark.asyncio
    async def test_list_threads_empty(self) -> None:
        mgr = CheckpointManager()
        threads = await mgr.list_threads()
        assert threads == []

    def test_memory_checkpointer(self) -> None:
        saver = create_memory_checkpointer()
        assert saver is not None

    def test_checkpoint_dir_created(self, tmp_path: object) -> None:
        import os
        from unittest.mock import patch

        with patch("src.framework.checkpoint.settings") as mock_settings:
            mock_settings.checkpoint_dir = str(tmp_path) + "/checkpoints"
            path = get_checkpoint_dir()
            assert path.exists()
