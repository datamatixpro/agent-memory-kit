"""Comprehensive test suite for agent-memory-kit."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_memory_kit import AgentMemoryStore, MemoryScope
from agent_memory_kit.cli import main as cli_main


def test_strict_multi_tenant_isolation() -> None:
    with AgentMemoryStore(":memory:") as store:
        rec_a = store.add(
            tenant_id="tenant_alpha",
            agent_id="agent_1",
            content="Alpha secret kubernetes production key rotation schedule",
            tags=["k8s", "secret"],
        )
        rec_b = store.add(
            tenant_id="tenant_beta",
            agent_id="agent_1",
            content="Beta secret kubernetes production key rotation schedule",
            tags=["k8s", "secret"],
        )

        # Direct get across tenants must return None
        assert store.get(rec_b.id, tenant_id="tenant_alpha") is None
        assert store.get(rec_a.id, tenant_id="tenant_beta") is None

        # Search across tenants must never leak
        hits_a = store.search("kubernetes secret rotation", tenant_id="tenant_alpha")
        assert len(hits_a) == 1
        assert hits_a[0].record.tenant_id == "tenant_alpha"
        assert hits_a[0].record.id == rec_a.id

        # Delete across tenants must be a no-op
        assert store.delete(rec_b.id, tenant_id="tenant_alpha") is False
        assert store.get(rec_b.id, tenant_id="tenant_beta") is not None

        # Export across tenants must only contain requesting tenant's records
        exported = store.export_jsonl(tenant_id="tenant_alpha")
        rows = [json.loads(line) for line in exported.splitlines() if line]
        assert len(rows) == 1
        assert rows[0]["tenant_id"] == "tenant_alpha"


def test_fts5_bm25_ranking_and_punctuation_safety() -> None:
    with AgentMemoryStore(":memory:") as store:
        store.add(
            tenant_id="t1",
            agent_id="a1",
            content="Weekly standup notes about lunch and office snacks.",
            importance=0.5,
        )
        target = store.add(
            tenant_id="t1",
            agent_id="a1",
            content="Enterprise Kubernetes ingress timeout fix: set proxy-read-timeout to 120s.",
            tags=["kubernetes", "ingress", "incident"],
            importance=0.9,
        )

        # Punctuation-heavy query should never crash FTS5
        hits = store.search("kubernetes: ingress (timeout)?!", tenant_id="t1")
        assert len(hits) >= 1
        assert hits[0].record.id == target.id
        assert hits[0].bm25_score > 0.0


def test_recency_decay_favors_fresher_memory() -> None:
    now = [1_700_000_000.0]
    with AgentMemoryStore(":memory:", clock=lambda: now[0]) as store:
        old = store.add(
            tenant_id="t1",
            agent_id="a1",
            content="Deploy pipeline uses canary rollout strategy.",
            importance=0.5,
        )
        now[0] += 30 * 24 * 3600  # 30 days later
        fresh = store.add(
            tenant_id="t1",
            agent_id="a1",
            content="Deploy pipeline uses canary rollout strategy.",
            importance=0.5,
        )

        hits = store.search("canary rollout strategy", tenant_id="t1", half_life_hours=24.0)
        assert len(hits) == 2
        assert hits[0].record.id == fresh.id
        assert hits[0].recency_score > hits[1].recency_score
        assert hits[1].record.id == old.id


def test_ttl_expiration_and_prune() -> None:
    now = [1_700_000_000.0]
    with AgentMemoryStore(":memory:", clock=lambda: now[0]) as store:
        temp = store.add(
            tenant_id="t1",
            agent_id="a1",
            scope=MemoryScope.WORKING,
            content="Short-lived OTP session context for checkout flow.",
            ttl_seconds=60.0,
        )
        perm = store.add(
            tenant_id="t1",
            agent_id="a1",
            scope=MemoryScope.SEMANTIC,
            content="Permanent checkout flow architecture specification.",
        )

        assert store.get(temp.id, tenant_id="t1") is not None
        assert len(store.search("checkout flow", tenant_id="t1")) == 2

        now[0] += 120.0
        assert store.get(temp.id, tenant_id="t1") is None
        hits = store.search("checkout flow", tenant_id="t1")
        assert [h.record.id for h in hits] == [perm.id]

        st_before = store.stats(tenant_id="t1")
        assert st_before.expired_records == 1
        assert st_before.active_records == 1

        pruned = store.prune_expired(tenant_id="t1")
        assert pruned == 1
        assert store.stats(tenant_id="t1").total_records == 1


def test_provenance_scope_filtering_and_compaction() -> None:
    with AgentMemoryStore(":memory:") as store:
        for i in range(5):
            store.add(
                tenant_id="t1",
                agent_id="a1",
                scope=MemoryScope.EPISODIC,
                content=f"Episodic event #{i} involving billing webhook.",
                importance=i * 0.2,
                source="webhook:stripe",
                provenance={"event_id": f"evt_{i}", "verified": True},
            )
        sem = store.add(
            tenant_id="t1",
            agent_id="a1",
            scope=MemoryScope.SEMANTIC,
            content="Billing webhook signature uses HMAC-SHA256.",
            importance=0.95,
            source="docs:stripe",
            provenance={"doc_version": "2026-01"},
        )

        sem_hits = store.search("billing webhook", tenant_id="t1", scopes=[MemoryScope.SEMANTIC])
        assert [h.record.id for h in sem_hits] == [sem.id]
        assert sem_hits[0].record.provenance == {"doc_version": "2026-01"}

        removed = store.compact(tenant_id="t1", agent_id="a1", max_records=2, scope=MemoryScope.EPISODIC)
        assert removed == 3
        assert store.stats(tenant_id="t1").by_scope["episodic"] == 2


def test_cli_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = str(tmp_path / "cli_test.db")
    assert cli_main([
        "--db", db, "add",
        "--tenant", "acme", "--agent", "ops",
        "--content", "Production Postgres primary is in ap-south-1",
        "--scope", "semantic", "--tags", "db,aws",
        "--source", "runbook:infra", "--provenance", '{"region":"ap-south-1"}',
        "--json",
    ]) == 0
    added = json.loads(capsys.readouterr().out)
    assert added["tenant_id"] == "acme"

    assert cli_main(["--db", db, "search", "--tenant", "acme", "--query", "Postgres ap-south-1", "--json"]) == 0
    hits = json.loads(capsys.readouterr().out)
    assert len(hits) == 1
    assert hits[0]["record"]["provenance"]["region"] == "ap-south-1"

    assert cli_main(["--db", db, "stats", "--tenant", "acme", "--json"]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["active_records"] == 1

    assert cli_main(["--db", db, "export", "--tenant", "acme"]) == 0
    exported = capsys.readouterr().out.strip()
    assert "ap-south-1" in exported

    assert cli_main(["--db", db, "prune", "--tenant", "acme"]) == 0
    assert "Pruned 0" in capsys.readouterr().out
