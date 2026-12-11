"""Re-embedding the semantic axis for an embedding mode switch."""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

from engram import reembed
from engram.models import DIMENSION_PREFIXES


def test_single_embeds_the_bare_content_and_six_axis_the_prefixed_one():
    assert reembed.embedding_input("hello", "single") == "hello"
    assert reembed.embedding_input("hello", "six_axis") == DIMENSION_PREFIXES["semantic"] + "hello"


def test_estimate_counts_calls_and_tokens():
    rows = [(1, "a" * 40)] * 5
    est = reembed.estimate(rows, "single", batch=2)
    assert est == {"memories": 5, "characters": 200, "estimated_tokens": 50, "api_calls": 3}


class _Conn:
    def __init__(self, rows):
        self.rows, self.updates, self.statements = rows, [], []

    async def fetch(self, sql, owner, after):
        assert "owner_id = $1" in sql and "NOT is_deleted" in sql
        return [{"id": i, "content": c} for i, c in self.rows if i > after]

    async def execute(self, sql, *a):
        self.statements.append(sql)

    async def executemany(self, sql, args):
        assert sql.startswith("UPDATE memory_nodes SET vec_semantic")
        self.updates.extend(args)

    @asynccontextmanager
    async def transaction(self):
        yield


def _patched(conn, embed):
    @asynccontextmanager
    async def tenant(pool, owner):
        yield conn

    return (
        patch.object(reembed, "get_pool", AsyncMock()),
        patch.object(reembed, "close_pool", AsyncMock()),
        patch.object(reembed, "tenant_connection", tenant),
        patch.object(reembed, "_embed_inputs", embed),
    )


@pytest.mark.asyncio
async def test_dry_run_neither_embeds_nor_writes():
    ids = sorted(uuid4() for _ in range(3))
    conn, embed = _Conn([(i, "text") for i in ids]), AsyncMock()
    p = _patched(conn, embed)
    with p[0], p[1], p[2], p[3]:
        await reembed.run(uuid4(), "single", 2, 0, True, reembed._NIL)
    embed.assert_not_awaited()
    assert conn.updates == []


@pytest.mark.asyncio
async def test_run_updates_only_the_semantic_axis_in_batches():
    owner = uuid4()
    ids = sorted(uuid4() for _ in range(3))
    conn = _Conn([(i, f"m{n}") for n, i in enumerate(ids)])
    embed = AsyncMock(side_effect=lambda texts: [[float(len(t))] for t in texts])
    p = _patched(conn, embed)
    with p[0], p[1], p[2], p[3]:
        await reembed.run(owner, "single", 2, 0, False, reembed._NIL)
    assert embed.await_count == 2
    assert [u[1] for u in conn.updates] == ids
    assert all(u[2] == owner for u in conn.updates)
    assert "SET LOCAL lock_timeout = '5s'" in conn.statements


@pytest.mark.asyncio
async def test_resume_skips_memories_already_done():
    ids = sorted(uuid4() for _ in range(3))
    conn = _Conn([(i, "t") for i in ids])
    embed = AsyncMock(side_effect=lambda texts: [[0.0] for _ in texts])
    p = _patched(conn, embed)
    with p[0], p[1], p[2], p[3]:
        await reembed.run(uuid4(), "single", 10, 0, False, ids[0])
    assert [u[1] for u in conn.updates] == ids[1:]
