# agent-memory-kit

**Lightweight SQLite Episodic & Working Memory Engine with Hybrid FTS5 BM25 Retrieval, TTL Expiration, Provenance, & Strict Multi-Tenant Isolation.**

Built by [Datamatix.pro](https://datamatix.pro) — Forward-Deployed AI Engineering for production agentic systems.

---

## Why `agent-memory-kit`?

Production AI agents need fast, inspectable, tenant-isolated memory without deploying a heavyweight vector cluster on Day 1.

`agent-memory-kit` runs on **pure Python 3.10+ stdlib (`sqlite3` + FTS5)** with zero external dependencies:

- **Hard SQL-enforced multi-tenant isolation:** Every `get`, `search`, `delete`, `compact`, `stats`, and `export_jsonl` query enforces `tenant_id` (+ optional `agent_id`) at the SQL `WHERE` layer — zero cross-tenant leakage.
- **Three memory scopes:** `working` (short-lived scratchpad with TTL), `episodic` (timestamped agent experiences), and `semantic` (durable facts & rules).
- **Hybrid BM25 + recency-decayed ranking:** Combines SQLite FTS5 Porter-stemmed BM25 relevance with exponential recency half-life decay, importance, and confidence weighting.
- **Full provenance & auditability:** Track `source` and structured `provenance` JSON metadata on every memory record, with one-command JSONL export and TTL pruning.

## Architecture

```mermaid
flowchart TB
    A[Agent Runtime<br/>tenant_id + agent_id] -->|add / search / prune| E[AgentMemoryStore]
    E --> SQL[(SQLite WAL Table<br/>memories + TTL + provenance)]
    SQL -->|Triggers AI/AD/AU| FTS[(FTS5 Virtual Table<br/>Porter + Unicode61 BM25)]
    FTS --> R[Hybrid Ranker<br/>55% BM25 · 20% Recency<br/>15% Importance · 10% Confidence]
    R --> H[Ranked Tenant-Isolated Hits]
```

## Quickstart

```bash
pip install -e ".[dev]"
pytest -v
python examples/memory_demo.py
```

### Python API

```python
from agent_memory_kit import AgentMemoryStore, MemoryScope

with AgentMemoryStore("agent_memory.db") as store:
    store.add(
        tenant_id="acme_corp",
        agent_id="fde_copilot",
        scope=MemoryScope.SEMANTIC,
        content="Acme Corp requires SOC2 Type II audit logs exported in JSONL every Friday.",
        tags=["compliance", "soc2", "audit"],
        importance=0.95,
        source="crm:salesforce",
        provenance={"ticket": "SF-4091"},
    )
    hits = store.search("SOC2 audit JSONL", tenant_id="acme_corp", agent_id="fde_copilot")
    for hit in hits:
        print(hit.combined_score, hit.record.content, hit.record.provenance)
```

## CLI Usage & Real Output

```bash
agent-memory --db demo.db add --tenant acme --agent fde \
  --content "Acme Corp requires SOC2 Type II audit logs exported in JSONL every Friday." \
  --scope semantic --tags soc2,audit --source crm:salesforce --importance 0.95

agent-memory --db demo.db search --tenant acme --query "SOC2 audit JSONL"
agent-memory --db demo.db stats --tenant acme
```

```text
Added mem_36b0477f7ce5 [acme/fde:semantic] source=crm:salesforce
agent-memory-kit :: 1 hit(s) for tenant='acme'
============================================================
1. [0.992] (semantic | bm25=1.00 recency=1.00 imp=0.95) mem_36b0477f7ce5
   Acme Corp requires SOC2 Type II audit logs exported in JSONL every Friday.
   source=crm:salesforce tags=['soc2', 'audit'] provenance={}
agent-memory-kit :: Store Statistics
========================================
Total records   : 1
Active records  : 1
Expired records : 0
By scope        : {'working': 0, 'episodic': 0, 'semantic': 1}
Tenants / Agents: 1 / 1
```

## License

Apache-2.0 — see [LICENSE](LICENSE).

---

Maintained by **[Datamatix.pro](https://datamatix.pro)** — Production Agentic AI Engineering & Affiliated Infrastructure.

---

## Enterprise, Pro Packs & Forward-Deployed Engineering

**Start free. Deploy with an engineering partner.** The single-node `agent-memory-kit` engine is open source under the [Apache License 2.0](LICENSE), and you can use, modify, and self-host it under those terms.

When your team needs to integrate persistent agent memory with your enterprise data and access policies, **[Datamatix.pro](https://datamatix.pro/)** offers commercial Pro Packs, ready-to-deploy governed agent kits, and **14-day Forward-Deployed Engineering sprints** that take a scoped workflow from discovery to production.

- **Enterprise Agent Infrastructure:** [Discuss a Pro Pack or enterprise deployment](mailto:info@datamatix.pro?subject=agent-memory-kit%20-%20Enterprise%20inquiry).
- **Related DMX Pack:** [Permission-Aware RAG Pipeline Pack](https://datamatix.pro/product/permission-aware-rag-pipeline-pack/).
- **Explore the stack:** [All nine Datamatix.pro open-core engines](https://github.com/datamatixpro/datamatixpro).
- **Talk to engineering:** [info@datamatix.pro](mailto:info@datamatix.pro) · [datamatix.pro](https://datamatix.pro/)
