"""Command-line interface for agent-memory-kit."""

from __future__ import annotations

import argparse
import json
import sys

from .store import AgentMemoryStore, MemoryScope


def _cmd_add(args: argparse.Namespace) -> int:
    tags = [t.strip() for t in args.tags.split(",") if t.strip()] if args.tags else []
    prov = json.loads(args.provenance) if args.provenance else {}
    with AgentMemoryStore(args.db) as store:
        rec = store.add(
            tenant_id=args.tenant,
            agent_id=args.agent,
            content=args.content,
            scope=MemoryScope(args.scope),
            tags=tags,
            importance=args.importance,
            confidence=args.confidence,
            source=args.source,
            provenance=prov,
            ttl_seconds=args.ttl,
        )
    if args.json:
        print(json.dumps(rec.to_dict(), indent=2))
    else:
        print(f"Added {rec.id} [{rec.tenant_id}/{rec.agent_id}:{rec.scope.value}] source={rec.source}")
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    scopes = [MemoryScope(s.strip()) for s in args.scopes.split(",") if s.strip()] if args.scopes else None
    with AgentMemoryStore(args.db) as store:
        hits = store.search(
            args.query,
            tenant_id=args.tenant,
            agent_id=args.agent,
            scopes=scopes,
            limit=args.limit,
        )
    if args.json:
        print(json.dumps([h.to_dict() for h in hits], indent=2))
        return 0
    if not hits:
        print("No matching memories found.")
        return 0
    print(f"agent-memory-kit :: {len(hits)} hit(s) for tenant='{args.tenant}'")
    print("=" * 60)
    for idx, hit in enumerate(hits, start=1):
        r = hit.record
        print(
            f"{idx}. [{hit.combined_score:.3f}] ({r.scope.value} | bm25={hit.bm25_score:.2f} "
            f"recency={hit.recency_score:.2f} imp={r.importance:.2f}) {r.id}"
        )
        print(f"   {r.content}")
        print(f"   source={r.source} tags={list(r.tags)} provenance={r.provenance}")
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    with AgentMemoryStore(args.db) as store:
        st = store.stats(tenant_id=args.tenant, agent_id=args.agent)
    if args.json:
        print(json.dumps(st.to_dict(), indent=2))
        return 0
    print("agent-memory-kit :: Store Statistics")
    print("=" * 40)
    print(f"Total records   : {st.total_records}")
    print(f"Active records  : {st.active_records}")
    print(f"Expired records : {st.expired_records}")
    print(f"By scope        : {st.by_scope}")
    print(f"Tenants / Agents: {st.tenants} / {st.agents}")
    return 0


def _cmd_prune(args: argparse.Namespace) -> int:
    with AgentMemoryStore(args.db) as store:
        removed = store.prune_expired(tenant_id=args.tenant, agent_id=args.agent)
    print(f"Pruned {removed} expired memory record(s).")
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    with AgentMemoryStore(args.db) as store:
        data = store.export_jsonl(
            tenant_id=args.tenant,
            agent_id=args.agent,
            include_expired=args.include_expired,
        )
    if data:
        print(data)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-memory",
        description="SQLite FTS5 multi-tenant episodic & working memory CLI.",
    )
    parser.add_argument("--db", default="agent_memory.db", help="Path to SQLite database file.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_add = sub.add_parser("add", help="Store a memory record.")
    p_add.add_argument("--tenant", required=True)
    p_add.add_argument("--agent", required=True)
    p_add.add_argument("--content", required=True)
    p_add.add_argument("--scope", choices=["working", "episodic", "semantic"], default="episodic")
    p_add.add_argument("--tags", default="")
    p_add.add_argument("--importance", type=float, default=0.5)
    p_add.add_argument("--confidence", type=float, default=1.0)
    p_add.add_argument("--source", default="cli")
    p_add.add_argument("--provenance", default="{}")
    p_add.add_argument("--ttl", type=float, default=None, help="Optional TTL in seconds.")
    p_add.add_argument("--json", action="store_true")
    p_add.set_defaults(func=_cmd_add)

    p_search = sub.add_parser("search", help="Search tenant-isolated memories with FTS5 BM25.")
    p_search.add_argument("--tenant", required=True)
    p_search.add_argument("--agent", default=None)
    p_search.add_argument("--query", required=True)
    p_search.add_argument("--scopes", default=None)
    p_search.add_argument("--limit", type=int, default=5)
    p_search.add_argument("--json", action="store_true")
    p_search.set_defaults(func=_cmd_search)

    p_stats = sub.add_parser("stats", help="Show store statistics.")
    p_stats.add_argument("--tenant", default=None)
    p_stats.add_argument("--agent", default=None)
    p_stats.add_argument("--json", action="store_true")
    p_stats.set_defaults(func=_cmd_stats)

    p_prune = sub.add_parser("prune", help="Delete expired memories.")
    p_prune.add_argument("--tenant", default=None)
    p_prune.add_argument("--agent", default=None)
    p_prune.set_defaults(func=_cmd_prune)

    p_exp = sub.add_parser("export", help="Export tenant memories as JSONL.")
    p_exp.add_argument("--tenant", required=True)
    p_exp.add_argument("--agent", default=None)
    p_exp.add_argument("--include-expired", action="store_true")
    p_exp.set_defaults(func=_cmd_export)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
