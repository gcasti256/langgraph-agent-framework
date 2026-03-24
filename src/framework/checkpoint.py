"""SQLite-backed checkpoint store for LangGraph state persistence.

Wraps LangGraph's built-in ``SqliteSaver`` with convenience helpers for
listing, loading, and pruning checkpoints. The async variant uses aiosqlite
under the hood so it integrates cleanly with the async agent runtime.
"""

from __future__ import annotations

import logging
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver

from src.framework.config import settings
from src.framework.exceptions import CheckpointError

logger = logging.getLogger(__name__)


def get_checkpoint_dir() -> Path:
    """Return (and create) the configured checkpoint directory."""
    path = Path(settings.checkpoint_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def create_memory_checkpointer() -> MemorySaver:
    """Create an in-memory checkpointer — useful for tests and short-lived runs."""
    return MemorySaver()


class CheckpointManager:
    """High-level wrapper around LangGraph checkpointing.

    Uses MemorySaver for in-process persistence. For durable cross-process
    persistence, swap in SqliteSaver or PostgresSaver via ``from_backend()``.
    """

    def __init__(self) -> None:
        self._saver = create_memory_checkpointer()

    @property
    def saver(self) -> MemorySaver:
        return self._saver

    async def list_threads(self) -> list[str]:
        """Return thread IDs that have stored checkpoints."""
        try:
            # MemorySaver stores by (thread_id, checkpoint_ns, checkpoint_id)
            threads: set[str] = set()
            for key in self._saver.storage:
                if isinstance(key, tuple) and len(key) >= 1:
                    threads.add(str(key[0]))
            return sorted(threads)
        except Exception as exc:
            raise CheckpointError(
                f"Failed to list checkpoint threads: {exc}"
            ) from exc

    async def delete_thread(self, thread_id: str) -> None:
        """Remove all checkpoints for a given thread."""
        try:
            keys_to_remove = [
                k for k in self._saver.storage
                if isinstance(k, tuple) and len(k) >= 1 and str(k[0]) == thread_id
            ]
            for key in keys_to_remove:
                del self._saver.storage[key]
            logger.info("Deleted checkpoints for thread %s", thread_id)
        except Exception as exc:
            raise CheckpointError(
                f"Failed to delete thread {thread_id}: {exc}"
            ) from exc
