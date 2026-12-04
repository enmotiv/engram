"""Frozen owners: background jobs skip them; admin can freeze and unfreeze."""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from uuid import uuid4

import pytest

from engram.scheduler import worker


class _Conn:
    def __init__(self, frozen: dict):
        self.frozen = frozen
        self.queries: list[str] = []

    async def fetch(self, query, *args):
        self.queries.append(query)
        assert "frozen_at IS NULL" in query
        return [{"id": oid} for oid, at in self.frozen.items() if at is None]

    async def fetchval(self, query, owner_id):
        return self.frozen.get(owner_id)


class _Pool:
    def __init__(self, frozen: dict):
        self.conn = _Conn(frozen)

    @asynccontextmanager
    async def acquire(self):
        yield self.conn


@pytest.fixture
def owners():
    live, archived = uuid4(), uuid4()
    return live, archived, _Pool({live: None, archived: datetime.now(timezone.utc)})


async def test_periodic_jobs_skip_frozen_owners(owners, monkeypatch):
    live, archived, pool = owners
    seen = []

    async def fake_process(pool_, oid):
        seen.append(oid)
        return {"memories_processed": 0, "edges_created": 0}

    monkeypatch.setattr("engram.services.dreamer.process_new_memories", fake_process)
    result = await worker.classify_all_unprocessed({"db_pool": pool})
    assert seen == [live]
    assert result["owners"] == 1


async def test_event_job_skips_frozen_owner(owners, monkeypatch):
    live, archived, pool = owners
    calls = []

    async def fake_process(pool_, oid):
        calls.append(oid)
        return {"memories_processed": 1}

    monkeypatch.setattr("engram.services.dreamer.process_new_memories", fake_process)
    assert await worker.classify_new_memories({"db_pool": pool}, str(archived)) == {
        "skipped": "frozen"
    }
    await worker.classify_new_memories({"db_pool": pool}, str(live))
    assert calls == [live]


class _RepoConn:
    def __init__(self, exists=True):
        self.exists = exists
        self.args = None

    async def fetchrow(self, query, owner_id, frozen):
        self.args = (owner_id, frozen)
        if not self.exists:
            return None
        return {"frozen_at": datetime.now(timezone.utc) if frozen else None}


async def test_set_owner_frozen():
    from engram.repositories.owner_repo import set_owner_frozen

    conn = _RepoConn()
    oid = uuid4()
    assert await set_owner_frozen(conn, oid, True) is not None
    assert conn.args == (oid, True)
    assert await set_owner_frozen(conn, oid, False) is None
    with pytest.raises(LookupError):
        await set_owner_frozen(_RepoConn(exists=False), oid, True)
