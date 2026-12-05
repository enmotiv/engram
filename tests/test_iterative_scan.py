"""Vector search keeps scanning past rows the owner filter removes."""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest


def test_default_is_relaxed_order():
    from engram.config import Settings

    assert Settings.model_fields["engram_vector_iterative_scan"].default == "relaxed_order"


@pytest.mark.parametrize(
    ("version", "supported"),
    [("0.8.2", True), ("0.8.0", True), ("0.10.1", True), ("0.7.4", False), (None, False)],
)
def test_version_support(version, supported):
    from engram.core.db import iterative_scan_supported

    assert iterative_scan_supported(version) is supported


def _pool(version):
    conn = MagicMock()
    conn.fetchval = AsyncMock(return_value=version)
    pool = MagicMock()

    @asynccontextmanager
    async def _acquire():
        yield conn

    pool.acquire = _acquire
    return pool


async def test_resolve_falls_back_on_old_pgvector():
    from engram.core.db import resolve_iterative_scan

    assert await resolve_iterative_scan(_pool("0.7.4"), "relaxed_order") == "off"
    assert await resolve_iterative_scan(_pool("0.8.2"), "relaxed_order") == "relaxed_order"
    assert await resolve_iterative_scan(_pool("0.8.2"), "off") == "off"
    with pytest.raises(ValueError):
        await resolve_iterative_scan(_pool("0.8.2"), "fast")


def _fake_conn(rows):
    conn = MagicMock()
    conn.execute = AsyncMock()
    conn.fetch = AsyncMock(return_value=rows)

    @asynccontextmanager
    async def _tx():
        yield

    conn.transaction = _tx
    return conn


@pytest.mark.parametrize("mode", ["relaxed_order", "strict_order", "off"])
async def test_search_axis_sets_mode_and_sorts(mode):
    from engram.services import read

    a, b = uuid4(), uuid4()
    conn = _fake_conn([{"id": a, "content": "a", "score": 0.4},
                       {"id": b, "content": "b", "score": 0.9}])

    @asynccontextmanager
    async def _tc(*_a, **_k):
        yield conn

    with patch.object(read, "tenant_connection", _tc), \
            patch.object(read.settings, "engram_vector_iterative_scan", mode):
        axis, results = await read._search_axis(MagicMock(), "semantic", [0.0], uuid4(), 5)

    assert axis == "semantic"
    assert [r[0] for r in results] == [b, a]
    sets = [c.args[0] for c in conn.execute.await_args_list]
    if mode == "off":
        assert sets == []
    else:
        assert sets == [f"SET LOCAL hnsw.iterative_scan = {mode}"]


async def test_candidate_count_logged():
    from structlog.testing import capture_logs

    from engram.services import read

    nid = uuid4()

    async def _axis(_pool, axis, *_a, **_k):
        return axis, ([(nid, 0.5)] if axis == "semantic" else [])

    with patch.object(read, "_search_axis", _axis), capture_logs() as logs:
        cands = await read._multi_axis_search(MagicMock(), {ax: [0.0] for ax in read.AXES}, uuid4())

    assert list(cands) == [nid]
    entry = next(e for e in logs if e["event"] == "read_path.candidates")
    assert entry["unique"] == 1
    assert entry["per_axis"]["semantic"] == 1
    assert sum(entry["per_axis"].values()) == 1


@pytest.mark.asyncio(loop_scope="session")
async def test_crowded_index_returns_own_rows(db_pool):
    """Another owner's rows fill the index's nearest neighbours: without an
    iterative scan the owner filter leaves nothing; with it, the owner's own
    rows come back."""
    import hashlib
    import random
    from contextlib import asynccontextmanager

    from engram.repositories import memory_repo
    from engram.services import read

    rng = random.Random(7)
    dims = 1024

    def near(axis_idx):
        v = [rng.gauss(0, 0.01) for _ in range(dims)]
        v[axis_idx] += 1.0
        return v

    mine, theirs = uuid4(), uuid4()
    async with db_pool.acquire() as conn:
        for oid in (mine, theirs):
            await conn.execute("INSERT INTO owners (id, label) VALUES ($1, $2)", oid, "crowding")
        for owner, n, idx in ((theirs, 200, 0), (mine, 5, 1)):
            for i in range(n):
                content = f"{owner}-{i}"
                await memory_repo.insert_memory(
                    conn, node_id=uuid4(), owner_id=owner, content=content,
                    content_hash=hashlib.sha256(content.encode()).hexdigest(),
                    source_type="observation", session_id=None,
                    embedding_model="test", embedding_dimensions=dims, salience=0.5,
                    vectors={ax: near(idx) for ax in read.AXES},
                )

    @asynccontextmanager
    async def _index_only(pool, owner_id):
        async with pool.acquire() as conn:
            # Small table: steer the planner to the vector index, as it
            # chooses on its own at production size.
            await conn.execute("SET enable_seqscan = off")
            await conn.execute("SET enable_sort = off")
            try:
                yield conn
            finally:
                await conn.execute("RESET enable_seqscan")
                await conn.execute("RESET enable_sort")

    cue = near(0)
    try:
        counts = {}
        for mode in ("off", "relaxed_order"):
            with patch.object(read, "tenant_connection", _index_only), \
                    patch.object(read.settings, "engram_vector_iterative_scan", mode):
                _, rows = await read._search_axis(db_pool, "semantic", cue, mine, 5)
            counts[mode] = len(rows)
        assert counts == {"off": 0, "relaxed_order": 5}
    finally:
        async with db_pool.acquire() as conn:
            await conn.execute("DELETE FROM memory_nodes WHERE owner_id = ANY($1)", [mine, theirs])
            await conn.execute("DELETE FROM owners WHERE id = ANY($1)", [mine, theirs])


@pytest.mark.parametrize("mode", ["relaxed_order", "strict_order", "off"])
async def test_dreamer_candidate_search_sets_mode(mode):
    from engram.services import dreamer

    conn = _fake_conn([])
    with patch.object(dreamer.settings, "engram_vector_iterative_scan", mode):
        await dreamer._find_candidates(conn, uuid4(), uuid4(), {ax: [0.0] for ax in dreamer.AXES})

    sets = [c.args[0] for c in conn.execute.await_args_list]
    assert sets == ([] if mode == "off" else [f"SET LOCAL hnsw.iterative_scan = {mode}"])
    # every search ran (one semantic + one per axis)
    assert conn.fetch.await_count == 1 + len(dreamer.AXES)


async def test_worker_startup_resolves_mode():
    from engram.scheduler import worker

    pool = _pool("0.7.4")
    with patch("engram.migrations.runner.run_migrations", AsyncMock()), \
            patch("engram.core.db.get_pool", AsyncMock(return_value=pool)), \
            patch.object(worker.settings, "engram_vector_iterative_scan", "relaxed_order"):
        await worker.startup({})
        assert worker.settings.engram_vector_iterative_scan == "off"


@pytest.mark.asyncio(loop_scope="session")
async def test_dreamer_crowded_index_finds_own_candidates(db_pool):
    """The Dreamer's candidate search has the same crowding guard as recall."""
    import hashlib
    import random
    from contextlib import asynccontextmanager

    from engram.repositories import memory_repo
    from engram.services import dreamer

    rng = random.Random(11)
    dims = 1024

    def vec(**weights):
        v = [rng.gauss(0, 0.01) for _ in range(dims)]
        for idx, w in weights.items():
            v[int(idx[1:])] += w
        return v

    mine, theirs = uuid4(), uuid4()
    async with db_pool.acquire() as conn:
        for oid in (mine, theirs):
            await conn.execute("INSERT INTO owners (id, label) VALUES ($1, $2)", oid, "crowding")
        # Theirs sit right on the cue; mine are similar enough to be
        # candidates (cosine ~0.89) but farther away than all of theirs.
        for owner, n, weights in ((theirs, 200, {"d0": 1.0}), (mine, 5, {"d0": 1.0, "d1": 0.5})):
            for i in range(n):
                content = f"{owner}-{i}"
                await memory_repo.insert_memory(
                    conn, node_id=uuid4(), owner_id=owner, content=content,
                    content_hash=hashlib.sha256(content.encode()).hexdigest(),
                    source_type="observation", session_id=None,
                    embedding_model="test", embedding_dimensions=dims, salience=0.5,
                    vectors={ax: vec(**weights) for ax in dreamer.AXES},
                )

    cue = {ax: vec(d0=1.0) for ax in dreamer.AXES}
    try:
        counts = {}
        for mode in ("off", "relaxed_order"):
            async with db_pool.acquire() as conn:
                await conn.execute("SET enable_seqscan = off")
                await conn.execute("SET enable_sort = off")
                try:
                    with patch.object(dreamer.settings, "engram_vector_iterative_scan", mode):
                        found = await dreamer._find_candidates(conn, uuid4(), mine, cue)
                finally:
                    await conn.execute("RESET enable_seqscan")
                    await conn.execute("RESET enable_sort")
            counts[mode] = len(found)
        assert counts == {"off": 0, "relaxed_order": 5}
    finally:
        async with db_pool.acquire() as conn:
            await conn.execute("DELETE FROM memory_nodes WHERE owner_id = ANY($1)", [mine, theirs])
            await conn.execute("DELETE FROM owners WHERE id = ANY($1)", [mine, theirs])
