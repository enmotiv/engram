"""Unit tests for dedup chains, type filtering, decay gating and lookup keys.

No database needed: repository calls are replaced with fakes.
"""

from contextlib import asynccontextmanager
from datetime import datetime
from uuid import uuid4

import pytest

from engram.config import Settings, settings
from engram.models import MemoryNode
from engram.services import dreamer, read


def _node(metadata=None, metadata_type=None):
    return MemoryNode(
        id=uuid4(),
        owner_id=uuid4(),
        content="x",
        content_hash="a" * 64,
        created_at=datetime.now(),
        last_accessed=datetime.now(),
        embedding_model="m",
        embedding_dimensions=1024,
        source_type="observation",
        metadata=metadata or {},
        metadata_type=metadata_type,
    )


# --- Type filter ---


def test_post_filter_uses_column_then_legacy_metadata():
    by_column = _node(metadata_type="task")
    legacy = _node(metadata={"type": "task"})
    other = _node(metadata_type="note")
    untyped = _node()
    nodes = {n.id: n for n in (by_column, legacy, other, untyped)}
    ranked = [{"id": n.id} for n in nodes.values()]

    kept = read._apply_post_filter(ranked, nodes, include_type="task")

    assert {r["id"] for r in kept} == {by_column.id, legacy.id}


def test_post_filter_column_wins_over_legacy_metadata():
    node = _node(metadata={"type": "task"}, metadata_type="note")
    kept = read._apply_post_filter(
        [{"id": node.id}], {node.id: node}, include_type="task"
    )
    assert kept == []


# --- Dedup ---


class _FakeConn:
    @asynccontextmanager
    async def transaction(self):
        yield


@pytest.fixture
def fake_dedup(monkeypatch):
    deleted: list = []
    transfers: list = []

    @asynccontextmanager
    async def fake_tenant_connection(pool, owner_id):
        yield _FakeConn()

    async def fake_transfer(conn, owner_id, src, dst):
        transfers.append((src, dst))
        return 1

    async def fake_soft_delete(conn, node_id, owner_id):
        deleted.append(node_id)

    monkeypatch.setattr(dreamer, "tenant_connection", fake_tenant_connection)
    monkeypatch.setattr(dreamer, "_transfer_edges", fake_transfer)
    monkeypatch.setattr(dreamer.memory_repo, "soft_delete", fake_soft_delete)
    return deleted, transfers, monkeypatch


async def test_dedup_chain_keeps_one_survivor(fake_dedup):
    deleted, transfers, monkeypatch = fake_dedup
    a, b, c = uuid4(), uuid4(), uuid4()
    # (A,B): A wins. (B,C): B is already gone, so C must merge into A.
    pairs = [
        {"node_a": a, "node_b": b, "act_a": 0.9, "act_b": 0.5, "sim": 0.97},
        {"node_a": b, "node_b": c, "act_a": 0.5, "act_b": 0.4, "sim": 0.96},
    ]

    async def fake_pairs(conn, owner_id):
        return pairs

    monkeypatch.setattr(dreamer.memory_repo, "find_near_duplicates", fake_pairs)

    stats = await dreamer.dedup_memories(None, uuid4())

    assert deleted == [b, c]
    assert a not in deleted
    assert transfers == [(b, a), (c, a)]
    assert stats["nodes_deleted"] == 2


async def test_dedup_skips_pair_already_merged(fake_dedup):
    deleted, _, monkeypatch = fake_dedup
    a, b = uuid4(), uuid4()
    pairs = [
        {"node_a": a, "node_b": b, "act_a": 0.9, "act_b": 0.5, "sim": 0.97},
        {"node_a": b, "node_b": a, "act_a": 0.5, "act_b": 0.9, "sim": 0.97},
    ]

    async def fake_pairs(conn, owner_id):
        return pairs

    monkeypatch.setattr(dreamer.memory_repo, "find_near_duplicates", fake_pairs)

    stats = await dreamer.dedup_memories(None, uuid4())

    assert deleted == [b]
    assert stats["nodes_deleted"] == 1


# --- Decay gating ---


async def test_decay_is_noop_when_flag_off(monkeypatch):
    called = False

    async def fake_decay(conn, owner_id):
        nonlocal called
        called = True
        return 5

    monkeypatch.setattr(settings, "engram_flag_activation_decay", False)
    monkeypatch.setattr(dreamer.memory_repo, "decay_activations", fake_decay)

    assert await dreamer.decay_activations(None, uuid4()) == 0
    assert called is False


def test_decay_sql_includes_memories_without_pinned_key():
    import inspect

    from engram.repositories import memory_repo

    src = inspect.getsource(memory_repo.decay_activations)
    assert "NOT (mn2.metadata->>'pinned' = 'true')" not in src
    assert "COALESCE(mn2.metadata->>'pinned', 'false') <> 'true'" in src


# --- Lookup keys ---


def test_meta_lookup_keys_parsing():
    s = Settings(
        openrouter_api_key="x",
        database_url="postgresql://x",
        engram_meta_lookup_keys=" external_id, client_ref ,,",
    )
    assert s.meta_lookup_keys_set == {"external_id", "client_ref"}


def test_post_filter_request_exclusion_overrides_server_default(monkeypatch):
    monkeypatch.setattr(read.settings, "engram_retrieval_exclude_tags", "note")
    summary = _node(metadata_type="summary")
    note = _node(metadata_type="note")
    nodes = {n.id: n for n in (summary, note)}
    ranked = [{"id": n.id} for n in nodes.values()]

    assert {r["id"] for r in read._apply_post_filter(ranked, nodes)} == {summary.id}
    kept = read._apply_post_filter(ranked, nodes, exclude_types=["summary"])
    assert {r["id"] for r in kept} == {note.id}
    kept = read._apply_post_filter(ranked, nodes, exclude_types=[])
    assert {r["id"] for r in kept} == {summary.id, note.id}


def test_post_filter_excludes_by_column_and_legacy_metadata(monkeypatch):
    monkeypatch.setattr(read.settings, "engram_retrieval_exclude_tags", "")
    by_column = _node(metadata_type="summary")
    legacy = _node(metadata={"type": "summary"})
    other = _node(metadata_type="note")
    nodes = {n.id: n for n in (by_column, legacy, other)}
    ranked = [{"id": n.id} for n in nodes.values()]

    kept = read._apply_post_filter(ranked, nodes, exclude_types=["summary"])
    assert {r["id"] for r in kept} == {other.id}
    assert read._apply_post_filter(ranked, nodes) == ranked


def test_include_type_ignores_exclusion():
    node = _node(metadata_type="summary")
    kept = read._apply_post_filter(
        [{"id": node.id}], {node.id: node},
        include_type="summary", exclude_types=["summary"],
    )
    assert kept == [{"id": node.id}]
