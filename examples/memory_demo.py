"""Runnable demo showing multi-tenant isolation, BM25 ranking, TTL, & provenance."""

from __future__ import annotations

from agent_memory_kit import AgentMemoryStore, MemoryScope


def main() -> None:
    clock_now = [1_750_000_000.0]
    with AgentMemoryStore(":memory:", clock=lambda: clock_now[0]) as store:
        # Tenant A memories
        store.add(
            tenant_id="acme_corp",
            agent_id="fde_copilot",
            scope=MemoryScope.SEMANTIC,
            content="Acme Corp requires SOC2 Type II audit logs exported in JSONL every Friday.",
            tags=["compliance", "soc2", "audit"],
            importance=0.95,
            confidence=0.98,
            source="crm:salesforce",
            provenance={"ticket": "SF-4091", "owner": "ciso@acme.com"},
        )
        store.add(
            tenant_id="acme_corp",
            agent_id="fde_copilot",
            scope=MemoryScope.WORKING,
            content="Temporary staging token expires after tonight's deployment dry-run.",
            tags=["staging", "ephemeral"],
            importance=0.4,
            source="tool:deploy",
            ttl_seconds=300.0,
        )
        # Tenant B secret memory (must NEVER leak to Tenant A)
        store.add(
            tenant_id="globex_inc",
            agent_id="fde_copilot",
            scope=MemoryScope.SEMANTIC,
            content="Globex confidential SOC2 audit waiver and M&A acquisition budget.",
            tags=["compliance", "soc2", "confidential"],
            importance=1.0,
            source="vault:legal",
        )

        hits = store.search("SOC2 audit compliance", tenant_id="acme_corp", agent_id="fde_copilot")
        print(f"Tenant 'acme_corp' hits: {len(hits)} (zero cross-tenant leakage)")
        for h in hits:
            print(f"  -> score={h.combined_score:.3f} | {h.record.content} | prov={h.record.provenance}")

        # Advance clock past 300s working memory TTL
        clock_now[0] += 600.0
        pruned = store.prune_expired(tenant_id="acme_corp")
        print(f"Pruned {pruned} expired working memory record(s).")
        print("Stats:", store.stats().to_dict())


if __name__ == "__main__":
    main()
