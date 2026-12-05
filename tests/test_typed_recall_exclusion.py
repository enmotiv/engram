"""A recall that asks for a type returns it even when that type is on the
global exclude list; untyped recalls still leave it out."""

import hashlib
import random
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest


@pytest.mark.asyncio(loop_scope="session")
async def test_requested_type_survives_global_exclusion(db_pool):
    from engram.repositories import memory_repo
    from engram.services import read

    rng = random.Random(3)
    dims = 1024

    def vec():
        v = [rng.gauss(0, 0.01) for _ in range(dims)]
        v[0] += 1.0
        return v

    owner = uuid4()
    async with db_pool.acquire() as conn:
        await conn.execute("INSERT INTO owners (id, label) VALUES ($1, $2)", owner, "typed")
        for i, (mtype, label) in enumerate([("summary-x", "summary"), (None, "plain"), (None, "plain2")]):
            content = f"{owner}-{label}-{i}"
            await memory_repo.insert_memory(
                conn, node_id=uuid4(), owner_id=owner, content=content,
                content_hash=hashlib.sha256(content.encode()).hexdigest(),
                source_type="observation", session_id=None,
                embedding_model="test", embedding_dimensions=dims, salience=0.5,
                vectors={ax: vec() for ax in read.AXES},
                metadata={"type": mtype} if mtype else {},
                metadata_type=mtype,
            )

    cue = {ax: vec() for ax in read.AXES}
    try:
        with patch.object(read, "embed_six_dimensions", AsyncMock(return_value=cue)), \
                patch.object(read.settings, "engram_flag_context_retrieval", True), \
                patch.object(read.settings, "engram_flag_reconsolidation", False), \
                patch.object(read.settings, "engram_retrieval_exclude_tags", "summary-x"):
            typed = await read.recall_memories(db_pool, owner, "cue", top_k=5, metadata_type="summary-x")
            untyped = await read.recall_memories(db_pool, owner, "cue", top_k=5)

        assert [m.metadata_type for m in typed.memories] == ["summary-x"]
        assert typed.memories and all("summary" in m.content for m in typed.memories)
        assert untyped.memories
        assert all(m.metadata_type != "summary-x" for m in untyped.memories)
    finally:
        async with db_pool.acquire() as conn:
            await conn.execute("DELETE FROM memory_nodes WHERE owner_id = $1", owner)
            await conn.execute("DELETE FROM owners WHERE id = $1", owner)
