"""SQLite + FTS5 BM25 multi-tenant agent memory store with TTL & provenance."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterable


class MemoryScope(str, Enum):
    WORKING = "working"
    EPISODIC = "episodic"
    SEMANTIC = "semantic"


@dataclass(frozen=True)
class MemoryRecord:
    id: str
    tenant_id: str
    agent_id: str
    scope: MemoryScope
    content: str
    tags: tuple[str, ...] = field(default_factory=tuple)
    importance: float = 0.5
    confidence: float = 1.0
    source: str = "agent"
    provenance: dict[str, Any] = field(default_factory=dict)
    created_at: float = 0.0
    updated_at: float = 0.0
    expires_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "tenant_id": self.tenant_id,
            "agent_id": self.agent_id,
            "scope": self.scope.value,
            "content": self.content,
            "tags": list(self.tags),
            "importance": self.importance,
            "confidence": self.confidence,
            "source": self.source,
            "provenance": dict(self.provenance),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "expires_at": self.expires_at,
        }


@dataclass(frozen=True)
class SearchHit:
    record: MemoryRecord
    bm25_score: float
    recency_score: float
    combined_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "record": self.record.to_dict(),
            "bm25_score": round(self.bm25_score, 4),
            "recency_score": round(self.recency_score, 4),
            "combined_score": round(self.combined_score, 4),
        }


@dataclass(frozen=True)
class MemoryStats:
    total_records: int
    active_records: int
    expired_records: int
    by_scope: dict[str, int]
    tenants: int
    agents: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_records": self.total_records,
            "active_records": self.active_records,
            "expired_records": self.expired_records,
            "by_scope": dict(self.by_scope),
            "tenants": self.tenants,
            "agents": self.agents,
        }


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS memories (
    rowid INTEGER PRIMARY KEY AUTOINCREMENT,
    id TEXT UNIQUE NOT NULL,
    tenant_id TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    scope TEXT NOT NULL,
    content TEXT NOT NULL,
    tags_text TEXT NOT NULL DEFAULT '',
    importance REAL NOT NULL DEFAULT 0.5,
    confidence REAL NOT NULL DEFAULT 1.0,
    source TEXT NOT NULL DEFAULT 'agent',
    provenance_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    expires_at REAL
);

CREATE INDEX IF NOT EXISTS idx_memories_tenant_agent_scope
    ON memories (tenant_id, agent_id, scope);
CREATE INDEX IF NOT EXISTS idx_memories_expires
    ON memories (expires_at);

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    content,
    tags_text,
    source,
    content='memories',
    content_rowid='rowid',
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, content, tags_text, source)
    VALUES (new.rowid, new.content, new.tags_text, new.source);
END;

CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content, tags_text, source)
    VALUES ('delete', old.rowid, old.content, old.tags_text, old.source);
END;

CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content, tags_text, source)
    VALUES ('delete', old.rowid, old.content, old.tags_text, old.source);
    INSERT INTO memories_fts(rowid, content, tags_text, source)
    VALUES (new.rowid, new.content, new.tags_text, new.source);
END;
"""

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def _build_fts_query(raw_query: str) -> str:
    tokens = _TOKEN_RE.findall(raw_query)
    if not tokens:
        return ""
    # OR-join quoted tokens so partial matches rank via BM25 without FTS syntax errors
    return " OR ".join(f'"{tok}"' for tok in dict.fromkeys(tokens))


class AgentMemoryStore:
    """SQLite-backed episodic, semantic, & working memory engine with strict tenant isolation."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._db_path = str(db_path)
        self._clock = clock or time.time
        self._conn = sqlite3.connect(self._db_path)
        self._conn.row_factory = sqlite3.Row
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "AgentMemoryStore":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    @staticmethod
    def _validate_identity(tenant_id: str, agent_id: str | None = None) -> None:
        if not tenant_id or not tenant_id.strip():
            raise ValueError("tenant_id must be a non-empty string.")
        if agent_id is not None and not agent_id.strip():
            raise ValueError("agent_id must be a non-empty string when provided.")

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> MemoryRecord:
        tags = tuple(t for t in str(row["tags_text"]).split(",") if t)
        return MemoryRecord(
            id=str(row["id"]),
            tenant_id=str(row["tenant_id"]),
            agent_id=str(row["agent_id"]),
            scope=MemoryScope(str(row["scope"])),
            content=str(row["content"]),
            tags=tags,
            importance=float(row["importance"]),
            confidence=float(row["confidence"]),
            source=str(row["source"]),
            provenance=json.loads(str(row["provenance_json"])),
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
            expires_at=float(row["expires_at"]) if row["expires_at"] is not None else None,
        )

    def add(
        self,
        *,
        tenant_id: str,
        agent_id: str,
        content: str,
        scope: MemoryScope | str = MemoryScope.EPISODIC,
        tags: Iterable[str] = (),
        importance: float = 0.5,
        confidence: float = 1.0,
        source: str = "agent",
        provenance: dict[str, Any] | None = None,
        ttl_seconds: float | None = None,
        memory_id: str | None = None,
    ) -> MemoryRecord:
        """Persist a memory record scoped strictly to (tenant_id, agent_id)."""
        self._validate_identity(tenant_id, agent_id)
        if not content or not content.strip():
            raise ValueError("content must be non-empty.")
        scope_enum = MemoryScope(scope) if isinstance(scope, str) else scope
        imp = max(0.0, min(1.0, float(importance)))
        conf = max(0.0, min(1.0, float(confidence)))
        clean_tags = tuple(dict.fromkeys(t.strip().lower() for t in tags if t and t.strip()))
        now = float(self._clock())
        expires_at = (now + float(ttl_seconds)) if ttl_seconds is not None else None
        mid = memory_id or f"mem_{uuid.uuid4().hex[:12]}"
        prov = dict(provenance or {})

        self._conn.execute(
            """
            INSERT INTO memories (
                id, tenant_id, agent_id, scope, content, tags_text,
                importance, confidence, source, provenance_json,
                created_at, updated_at, expires_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                mid,
                tenant_id,
                agent_id,
                scope_enum.value,
                content.strip(),
                ",".join(clean_tags),
                imp,
                conf,
                source.strip() or "agent",
                json.dumps(prov, sort_keys=True),
                now,
                now,
                expires_at,
            ),
        )
        self._conn.commit()
        return MemoryRecord(
            id=mid,
            tenant_id=tenant_id,
            agent_id=agent_id,
            scope=scope_enum,
            content=content.strip(),
            tags=clean_tags,
            importance=imp,
            confidence=conf,
            source=source.strip() or "agent",
            provenance=prov,
            created_at=now,
            updated_at=now,
            expires_at=expires_at,
        )

    def get(
        self,
        memory_id: str,
        *,
        tenant_id: str,
        agent_id: str | None = None,
        include_expired: bool = False,
    ) -> MemoryRecord | None:
        self._validate_identity(tenant_id, agent_id)
        clauses = ["id = ?", "tenant_id = ?"]
        params: list[Any] = [memory_id, tenant_id]
        if agent_id is not None:
            clauses.append("agent_id = ?")
            params.append(agent_id)
        if not include_expired:
            clauses.append("(expires_at IS NULL OR expires_at > ?)")
            params.append(float(self._clock()))
        row = self._conn.execute(
            f"SELECT * FROM memories WHERE {' AND '.join(clauses)}",
            params,
        ).fetchone()
        return self._row_to_record(row) if row else None

    def delete(self, memory_id: str, *, tenant_id: str, agent_id: str | None = None) -> bool:
        self._validate_identity(tenant_id, agent_id)
        clauses = ["id = ?", "tenant_id = ?"]
        params: list[Any] = [memory_id, tenant_id]
        if agent_id is not None:
            clauses.append("agent_id = ?")
            params.append(agent_id)
        cur = self._conn.execute(
            f"DELETE FROM memories WHERE {' AND '.join(clauses)}",
            params,
        )
        self._conn.commit()
        return cur.rowcount > 0

    def search(
        self,
        query: str,
        *,
        tenant_id: str,
        agent_id: str | None = None,
        scopes: Iterable[MemoryScope | str] | None = None,
        limit: int = 10,
        half_life_hours: float = 168.0,
        min_confidence: float = 0.0,
    ) -> list[SearchHit]:
        """Hybrid FTS5 BM25 + recency-decay + importance/confidence retrieval."""
        self._validate_identity(tenant_id, agent_id)
        fts_query = _build_fts_query(query)
        if not fts_query:
            return []

        now = float(self._clock())
        clauses = [
            "memories_fts MATCH ?",
            "m.tenant_id = ?",
            "(m.expires_at IS NULL OR m.expires_at > ?)",
            "m.confidence >= ?",
        ]
        params: list[Any] = [fts_query, tenant_id, now, float(min_confidence)]

        if agent_id is not None:
            clauses.append("m.agent_id = ?")
            params.append(agent_id)
        if scopes is not None:
            scope_vals = [
                (s.value if isinstance(s, MemoryScope) else MemoryScope(s).value)
                for s in scopes
            ]
            if scope_vals:
                placeholders = ",".join("?" for _ in scope_vals)
                clauses.append(f"m.scope IN ({placeholders})")
                params.extend(scope_vals)

        candidate_limit = max(limit * 5, 50)
        sql = f"""
            SELECT m.*, bm25(memories_fts, 2.0, 1.5, 0.5) AS raw_bm25
            FROM memories_fts
            JOIN memories m ON m.rowid = memories_fts.rowid
            WHERE {' AND '.join(clauses)}
            ORDER BY raw_bm25 ASC
            LIMIT ?
        """
        params.append(candidate_limit)
        rows = self._conn.execute(sql, params).fetchall()
        if not rows:
            return []

        # SQLite FTS5 bm25() returns negative numbers where more negative == better match.
        magnitudes = [max(0.0, -float(r["raw_bm25"])) for r in rows]
        max_mag = max(magnitudes) if magnitudes else 1.0
        if max_mag <= 0.0:
            max_mag = 1.0

        hits: list[SearchHit] = []
        hl = max(0.01, float(half_life_hours))
        for row, mag in zip(rows, magnitudes):
            rec = self._row_to_record(row)
            bm25_norm = mag / max_mag
            age_hours = max(0.0, (now - rec.created_at) / 3600.0)
            recency = math.exp(-math.log(2.0) * age_hours / hl)
            # Hybrid weighting: 55% lexical BM25, 20% recency, 15% importance, 10% confidence
            combined = (
                0.55 * bm25_norm
                + 0.20 * recency
                + 0.15 * rec.importance
                + 0.10 * rec.confidence
            )
            hits.append(
                SearchHit(
                    record=rec,
                    bm25_score=bm25_norm,
                    recency_score=recency,
                    combined_score=combined,
                )
            )

        hits.sort(key=lambda h: h.combined_score, reverse=True)
        return hits[: max(1, int(limit))]

    def prune_expired(
        self,
        *,
        tenant_id: str | None = None,
        agent_id: str | None = None,
    ) -> int:
        now = float(self._clock())
        clauses = ["expires_at IS NOT NULL", "expires_at <= ?"]
        params: list[Any] = [now]
        if tenant_id is not None:
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        if agent_id is not None:
            clauses.append("agent_id = ?")
            params.append(agent_id)
        cur = self._conn.execute(
            f"DELETE FROM memories WHERE {' AND '.join(clauses)}",
            params,
        )
        self._conn.commit()
        return int(cur.rowcount)

    def compact(
        self,
        *,
        tenant_id: str,
        agent_id: str,
        max_records: int,
        scope: MemoryScope | str | None = None,
    ) -> int:
        """Prune lowest-importance/oldest memories beyond max_records for a tenant+agent."""
        self._validate_identity(tenant_id, agent_id)
        clauses = ["tenant_id = ?", "agent_id = ?"]
        params: list[Any] = [tenant_id, agent_id]
        if scope is not None:
            scope_val = scope.value if isinstance(scope, MemoryScope) else MemoryScope(scope).value
            clauses.append("scope = ?")
            params.append(scope_val)

        rows = self._conn.execute(
            f"""
            SELECT id FROM memories
            WHERE {' AND '.join(clauses)}
            ORDER BY importance DESC, created_at DESC
            """,
            params,
        ).fetchall()
        if len(rows) <= max_records:
            return 0
        to_delete = [str(r["id"]) for r in rows[max(0, max_records):]]
        placeholders = ",".join("?" for _ in to_delete)
        cur = self._conn.execute(
            f"DELETE FROM memories WHERE tenant_id = ? AND agent_id = ? AND id IN ({placeholders})",
            [tenant_id, agent_id, *to_delete],
        )
        self._conn.commit()
        return int(cur.rowcount)

    def stats(
        self,
        *,
        tenant_id: str | None = None,
        agent_id: str | None = None,
    ) -> MemoryStats:
        now = float(self._clock())
        clauses: list[str] = []
        params: list[Any] = []
        if tenant_id is not None:
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        if agent_id is not None:
            clauses.append("agent_id = ?")
            params.append(agent_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        rows = self._conn.execute(
            f"SELECT scope, tenant_id, agent_id, expires_at FROM memories {where}",
            params,
        ).fetchall()

        by_scope = {s.value: 0 for s in MemoryScope}
        active = 0
        expired = 0
        tenants: set[str] = set()
        agents: set[str] = set()
        for r in rows:
            tenants.add(str(r["tenant_id"]))
            agents.add(str(r["agent_id"]))
            exp = r["expires_at"]
            if exp is not None and float(exp) <= now:
                expired += 1
            else:
                active += 1
                by_scope[str(r["scope"])] = by_scope.get(str(r["scope"]), 0) + 1

        return MemoryStats(
            total_records=len(rows),
            active_records=active,
            expired_records=expired,
            by_scope=by_scope,
            tenants=len(tenants),
            agents=len(agents),
        )

    def export_jsonl(
        self,
        *,
        tenant_id: str,
        agent_id: str | None = None,
        include_expired: bool = False,
    ) -> str:
        self._validate_identity(tenant_id, agent_id)
        clauses = ["tenant_id = ?"]
        params: list[Any] = [tenant_id]
        if agent_id is not None:
            clauses.append("agent_id = ?")
            params.append(agent_id)
        if not include_expired:
            clauses.append("(expires_at IS NULL OR expires_at > ?)")
            params.append(float(self._clock()))
        rows = self._conn.execute(
            f"SELECT * FROM memories WHERE {' AND '.join(clauses)} ORDER BY created_at ASC",
            params,
        ).fetchall()
        lines = [json.dumps(self._row_to_record(r).to_dict(), sort_keys=True) for r in rows]
        return "\n".join(lines)
