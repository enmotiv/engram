"""Hard delete by node: DELETE /v1/memories/{id}?hard=true and the batch route."""

import hashlib
from uuid import uuid4

import pytest_asyncio

from tests.conftest import auth_headers, insert_owner


@pytest_asyncio.fixture()
async def tenant_pair(db_pool):
    """Two owners in one tenant, each with an owner-scoped key.

    Returns (owner_x, key_x, owner_y, key_y).
    """
    tenant = uuid4()
    out = []
    async with db_pool.acquire() as conn:
        for label in ("hd-x", "hd-y"):
            owner = uuid4()
            key = f"test_key_{label}_{uuid4().hex[:16]}"
            await insert_owner(conn, owner, label, tenant_id=tenant)
            await conn.execute(
                "INSERT INTO api_keys (owner_id, key_hash, label) VALUES ($1, $2, $3)",
                owner, hashlib.sha256(key.encode()).hexdigest(), label,
            )
            out += [owner, key]
    return tuple(out)


async def _create(client, key, content):
    r = await client.post(
        "/v1/memories",
        json={"content": content, "source_type": "observation"},
        headers=auth_headers(key),
    )
    assert r.status_code == 201, r.text
    return r.json()["data"]["id"]


async def _edge(db_pool, owner, source, target, axis="semantic"):
    async with db_pool.acquire() as conn:
        await conn.execute(
            "INSERT INTO edges (id, owner_id, source_id, target_id, edge_type, axis, weight) "
            "VALUES ($1, $2, $3, $4, 'associative', $5, 0.5)",
            uuid4(), owner, source, target, axis,
        )


async def _derive(db_pool, owner, node, source_owner):
    async with db_pool.acquire() as conn:
        await conn.execute(
            "INSERT INTO derivations (derived_node_id, owner_id, source_owner_id) "
            "VALUES ($1, $2, $3)",
            node, owner, source_owner,
        )


async def _counts(db_pool, node_id):
    async with db_pool.acquire() as conn:
        return await conn.fetchrow(
            "SELECT (SELECT count(*) FROM memory_nodes WHERE id = $1) AS nodes, "
            "(SELECT count(*) FROM edges WHERE source_id = $1 OR target_id = $1) AS edges, "
            "(SELECT count(*) FROM derivations WHERE derived_node_id = $1) AS derivations",
            node_id,
        )


async def test_hard_delete_removes_node_edges_and_derivations(client, db_pool, tenant_pair):
    x, key_x, y, _ = tenant_pair
    a = await _create(client, key_x, "hard delete: node a")
    b = await _create(client, key_x, "hard delete: node b")
    c = await _create(client, key_x, "hard delete: node c")
    # a -> b on two axes, c -> a, a self-loop, and b -> c (must survive).
    await _edge(db_pool, x, a, b, "semantic")
    await _edge(db_pool, x, a, b, "temporal")
    await _edge(db_pool, x, c, a)
    await _edge(db_pool, x, a, a, "action")
    await _edge(db_pool, x, b, c)
    await _derive(db_pool, x, a, x)
    await _derive(db_pool, x, a, y)
    await _derive(db_pool, x, b, y)

    r = await client.delete(f"/v1/memories/{a}?hard=true", headers=auth_headers(key_x))
    assert r.status_code == 200, r.text
    assert r.json()["data"] == {
        "id": a,
        "deleted": True,
        "deleted_nodes": 1,
        "deleted_edges": 4,
        "deleted_derivations": 2,
    }

    left = await _counts(db_pool, a)
    assert (left["nodes"], left["edges"], left["derivations"]) == (0, 0, 0)
    # Unrelated rows are untouched.
    b_left = await _counts(db_pool, b)
    assert (b_left["nodes"], b_left["edges"], b_left["derivations"]) == (1, 1, 1)

    # Gone for good: a second hard delete is a 404, and so is a GET.
    r = await client.delete(f"/v1/memories/{a}?hard=true", headers=auth_headers(key_x))
    assert r.status_code == 404
    r = await client.get(f"/v1/memories/{a}", headers=auth_headers(key_x))
    assert r.status_code == 404


async def test_hard_delete_other_owner_is_404_and_untouched(client, db_pool, tenant_pair):
    x, key_x, y, key_y = tenant_pair
    a = await _create(client, key_x, "hard delete: x owns this")
    b = await _create(client, key_x, "hard delete: x owns this too")
    await _edge(db_pool, x, a, b)
    await _derive(db_pool, x, a, y)

    # Same tenant, different owner: not visible to y's owner-scoped key.
    r = await client.delete(f"/v1/memories/{a}?hard=true", headers=auth_headers(key_y))
    assert r.status_code == 404
    left = await _counts(db_pool, a)
    assert (left["nodes"], left["edges"], left["derivations"]) == (1, 1, 1)

    r = await client.get(f"/v1/memories/{a}", headers=auth_headers(key_x))
    assert r.status_code == 200


async def test_hard_delete_unknown_id_is_404(client, tenant_pair):
    _, key_x, _, _ = tenant_pair
    r = await client.delete(f"/v1/memories/{uuid4()}?hard=true", headers=auth_headers(key_x))
    assert r.status_code == 404


async def test_hard_delete_after_soft_delete(client, db_pool, tenant_pair):
    """A soft-deleted node can still be deleted permanently."""
    _, key_x, _, _ = tenant_pair
    a = await _create(client, key_x, "hard delete: soft first")
    r = await client.delete(f"/v1/memories/{a}", headers=auth_headers(key_x))
    assert r.status_code == 200
    r = await client.delete(f"/v1/memories/{a}?hard=true", headers=auth_headers(key_x))
    assert r.status_code == 200
    assert r.json()["data"]["deleted_nodes"] == 1
    assert (await _counts(db_pool, a))["nodes"] == 0


async def test_soft_delete_unchanged(client, db_pool, tenant_pair):
    """Without ?hard the route soft-deletes: the row and its edges stay."""
    x, key_x, _, _ = tenant_pair
    a = await _create(client, key_x, "hard delete: soft stays")
    b = await _create(client, key_x, "hard delete: soft neighbour")
    await _edge(db_pool, x, a, b)

    for path in (f"/v1/memories/{a}", f"/v1/memories/{a}?hard=false"):
        r = await client.delete(path, headers=auth_headers(key_x))
        if path.endswith("false"):
            assert r.status_code == 404  # already soft-deleted
            continue
        assert r.status_code == 200
        assert r.json()["data"] == {"id": a, "deleted": True}

    async with db_pool.acquire() as conn:
        is_deleted = await conn.fetchval(
            "SELECT is_deleted FROM memory_nodes WHERE id = $1", a
        )
    assert is_deleted is True
    left = await _counts(db_pool, a)
    assert (left["nodes"], left["edges"]) == (1, 1)


async def test_hard_delete_works_when_owner_frozen(client, db_pool, tenant_pair):
    """Freezing stops background jobs only; explicit deletes still apply."""
    x, key_x, _, _ = tenant_pair
    a = await _create(client, key_x, "hard delete: frozen owner")
    async with db_pool.acquire() as conn:
        await conn.execute("UPDATE owners SET frozen_at = now() WHERE id = $1", x)
    try:
        r = await client.delete(f"/v1/memories/{a}?hard=true", headers=auth_headers(key_x))
        assert r.status_code == 200
        assert (await _counts(db_pool, a))["nodes"] == 0
    finally:
        async with db_pool.acquire() as conn:
            await conn.execute("UPDATE owners SET frozen_at = NULL WHERE id = $1", x)


async def test_batch_hard_delete(client, db_pool, tenant_pair):
    x, key_x, y, key_y = tenant_pair
    a = await _create(client, key_x, "hard delete batch: a")
    b = await _create(client, key_x, "hard delete batch: b")
    c = await _create(client, key_x, "hard delete batch: c")
    other = await _create(client, key_y, "hard delete batch: y's node")
    await _edge(db_pool, x, a, b)  # counted once, though both ends go
    await _edge(db_pool, x, b, c)
    await _derive(db_pool, x, b, y)
    missing = str(uuid4())

    r = await client.post(
        "/v1/memories/hard-delete",
        json={"ids": [a, b, a, other, missing]},
        headers=auth_headers(key_x),
    )
    assert r.status_code == 200, r.text
    data = r.json()["data"]
    assert data["deleted_nodes"] == 2
    assert data["deleted_edges"] == 2
    assert data["deleted_derivations"] == 1
    assert data["deleted_ids"] == [a, b]
    assert data["not_found"] == [other, missing]

    assert (await _counts(db_pool, c))["nodes"] == 1
    assert (await _counts(db_pool, c))["edges"] == 0
    assert (await _counts(db_pool, other))["nodes"] == 1


async def test_batch_hard_delete_limits(client, tenant_pair):
    _, key_x, _, _ = tenant_pair
    r = await client.post(
        "/v1/memories/hard-delete", json={"ids": []}, headers=auth_headers(key_x)
    )
    assert r.status_code == 400
    r = await client.post(
        "/v1/memories/hard-delete",
        json={"ids": [str(uuid4()) for _ in range(501)]},
        headers=auth_headers(key_x),
    )
    assert r.status_code == 400
