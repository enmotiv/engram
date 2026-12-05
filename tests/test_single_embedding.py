"""Single embedding mode: one vector per memory, stored in vec_semantic."""

import hashlib
import random
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

_DIMS = 1024


def test_single_is_the_default_mode():
    from engram.config import Settings

    assert Settings.model_fields["engram_embedding_mode"].default == "single"


def test_stored_axes():
    from engram.models import AXES, stored_axes

    assert stored_axes("single") == ["semantic"]
    assert stored_axes("six_axis") == list(AXES)


def test_single_mode_confidence_comes_from_similarity():
    from engram.models import ConfidenceLevel, compute_confidence

    def conf(sim):
        return compute_confidence({"dims_matched": 1, "convergence_score": sim}, single=True)

    assert conf(0.8) == ConfidenceLevel.HIGH
    assert conf(0.6) == ConfidenceLevel.MEDIUM
    assert conf(0.4) == ConfidenceLevel.LOW
    # Six axis rules unchanged: one axis is never more than low there.
    assert compute_confidence({"dims_matched": 1, "convergence_score": 0.8}) == ConfidenceLevel.LOW


@pytest.mark.asyncio
async def test_embed_single_sends_the_text_once_without_a_prefix():
    from engram.services import embedding

    data = [MagicMock(embedding=[3.0, 4.0])]
    response = MagicMock(data=data, usage=MagicMock(prompt_tokens=2), model="m")
    raw = MagicMock(parse=MagicMock(return_value=response), headers={})
    client = MagicMock()
    client.embeddings.with_raw_response.create = AsyncMock(return_value=raw)
    with patch.object(embedding, "get_client", return_value=client):
        out = await embedding.embed_single("hello")
    assert client.embeddings.with_raw_response.create.await_args.kwargs["input"] == ["hello"]
    assert out == {"semantic": [0.6, 0.8]}


def _vec(rng, hot: int) -> list[float]:
    v = [rng.gauss(0, 0.01) for _ in range(_DIMS)]
    v[hot] += 1.0
    return v


@pytest.mark.asyncio(loop_scope="session")
async def test_write_stores_one_vector(db_pool, single_mode):  # noqa: ARG001
    from engram.models import SourceType
    from engram.services import write

    rng = random.Random(1)
    owner = uuid4()
    async with db_pool.acquire() as conn:
        await conn.execute("INSERT INTO owners (id, label) VALUES ($1, $2)", owner, "single-w")
    try:
        with patch.object(write, "embed_single", AsyncMock(return_value={"semantic": _vec(rng, 0)})), \
                patch.object(write, "embed_six_dimensions", AsyncMock(side_effect=AssertionError)):
            res = await write.encode_memory(db_pool, owner, "one vector", SourceType.OBSERVATION)
        async with db_pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT vec_semantic IS NOT NULL AS sem, "
                "num_nonnulls(vec_temporal, vec_emotional, vec_sensory, vec_action, vec_procedural) AS others "
                "FROM memory_nodes WHERE id = $1",
                __import__("uuid").UUID(res["id"]),
            )
        assert row["sem"] is True
        assert row["others"] == 0
    finally:
        async with db_pool.acquire() as conn:
            await conn.execute("DELETE FROM memory_nodes WHERE owner_id = $1", owner)
            await conn.execute("DELETE FROM owners WHERE id = $1", owner)


async def _insert(conn, owner, content, vectors):  # noqa: ANN001
    from engram.repositories import memory_repo

    nid = uuid4()
    await memory_repo.insert_memory(
        conn, node_id=nid, owner_id=owner, content=content,
        content_hash=hashlib.sha256(content.encode()).hexdigest(),
        source_type="observation", session_id=None,
        embedding_model="test", embedding_dimensions=_DIMS, salience=0.5,
        vectors=vectors,
    )
    return nid


@pytest.mark.asyncio(loop_scope="session")
async def test_recall_ranks_by_the_one_vector(db_pool, single_mode):  # noqa: ARG001
    from engram.services import read

    rng = random.Random(2)
    owner = uuid4()
    async with db_pool.acquire() as conn:
        await conn.execute("INSERT INTO owners (id, label) VALUES ($1, $2)", owner, "single-r")
        near = await _insert(conn, owner, "the near memory", {"semantic": _vec(rng, 0)})
        await _insert(conn, owner, "a far memory", {"semantic": _vec(rng, 1)})
        await _insert(conn, owner, "another far memory", {"semantic": _vec(rng, 2)})
    try:
        with patch.object(read, "embed_six_dimensions", AsyncMock(side_effect=AssertionError)):
            res = await read.recall_memories(
                db_pool, owner, "zzz", top_k=3, cue_vectors={"semantic": _vec(rng, 0)},
            )
        assert res.memories
        assert res.memories[0].id == str(near)
        assert res.memories[0].matched_axes == ["semantic"]
        assert res.confidence.value == "high"
    finally:
        async with db_pool.acquire() as conn:
            await conn.execute("DELETE FROM memory_nodes WHERE owner_id = $1", owner)
            await conn.execute("DELETE FROM owners WHERE id = $1", owner)


@pytest.mark.asyncio(loop_scope="session")
async def test_recall_embeds_the_cue_once(db_pool, single_mode):  # noqa: ARG001
    from engram.services import read

    rng = random.Random(4)
    owner = uuid4()
    async with db_pool.acquire() as conn:
        await conn.execute("INSERT INTO owners (id, label) VALUES ($1, $2)", owner, "single-c")
        await _insert(conn, owner, "a memory to find", {"semantic": _vec(rng, 0)})
    try:
        embed = AsyncMock(return_value={"semantic": _vec(rng, 0)})
        with patch.object(read, "embed_single", embed), \
                patch.object(read, "embed_six_dimensions", AsyncMock(side_effect=AssertionError)):
            res = await read.recall_memories(db_pool, owner, "find it", top_k=1)
        embed.assert_awaited_once_with("find it")
        assert len(res.memories) == 1
    finally:
        async with db_pool.acquire() as conn:
            await conn.execute("DELETE FROM memory_nodes WHERE owner_id = $1", owner)
            await conn.execute("DELETE FROM owners WHERE id = $1", owner)


@pytest.mark.asyncio(loop_scope="session")
async def test_dreamer_searches_only_the_stored_vector(db_pool, single_mode):  # noqa: ARG001
    from engram.services import dreamer

    rng = random.Random(5)
    owner = uuid4()
    async with db_pool.acquire() as conn:
        await conn.execute("INSERT INTO owners (id, label) VALUES ($1, $2)", owner, "single-d")
        await _insert(conn, owner, "first linked memory", {"semantic": _vec(rng, 0)})
        await _insert(conn, owner, "second linked memory", {"semantic": _vec(rng, 0)})
    try:
        stats = await dreamer.process_new_memories(db_pool, owner)
        assert stats["memories_processed"] == 2
        assert stats["candidates_evaluated"] >= 1
    finally:
        async with db_pool.acquire() as conn:
            await conn.execute("DELETE FROM edges WHERE owner_id = $1", owner)
            await conn.execute("DELETE FROM memory_nodes WHERE owner_id = $1", owner)
            await conn.execute("DELETE FROM owners WHERE id = $1", owner)
