"""agent-memory-kit: SQLite episodic & working memory with FTS5 BM25 & tenant isolation."""

from .store import (
    AgentMemoryStore,
    MemoryRecord,
    MemoryScope,
    MemoryStats,
    SearchHit,
)

__all__ = [
    "AgentMemoryStore",
    "MemoryRecord",
    "MemoryScope",
    "MemoryStats",
    "SearchHit",
]
__version__ = "0.1.0"
