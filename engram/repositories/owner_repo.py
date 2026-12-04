"""Owner and API key repository."""

from __future__ import annotations

import secrets
from datetime import datetime
from uuid import UUID

import asyncpg

from engram.utilities.hashing import hash_api_key


async def create_api_key(
    conn: asyncpg.Connection,
    owner_id: UUID,
    label: str = "",
    rate_limit_reads: int = 100,
    rate_limit_writes: int = 50,
    scope: str = "owner",
) -> tuple[str, UUID]:
    """Create a new API key for an owner. Returns (raw_key, key_id).

    The raw key is returned ONCE — it's never stored or retrievable after this.
    """
    raw_key = f"engram-v2-{secrets.token_hex(24)}"
    key_hash = hash_api_key(raw_key)

    key_id = await conn.fetchval(
        "INSERT INTO api_keys "
        "(owner_id, key_hash, label, rate_limit_reads, rate_limit_writes, scope) "
        "VALUES ($1, $2, $3, $4, $5, $6) RETURNING id",
        owner_id,
        key_hash,
        label,
        rate_limit_reads,
        rate_limit_writes,
        scope,
    )

    return raw_key, key_id


async def revoke_api_key(
    conn: asyncpg.Connection,
    key_id: UUID,
    owner_id: UUID,
) -> str | None:
    """Revoke an API key. Returns its key_hash if found and revoked, else None."""
    return await conn.fetchval(
        "UPDATE api_keys SET revoked_at = NOW() "
        "WHERE id = $1 AND owner_id = $2 AND revoked_at IS NULL "
        "RETURNING key_hash",
        key_id,
        owner_id,
    )


async def list_api_keys(
    conn: asyncpg.Connection,
    owner_id: UUID,
) -> list[asyncpg.Record]:
    """List API keys for an owner (metadata only, never the hash)."""
    return await conn.fetch(
        "SELECT id, label, scope, rate_limit_reads, rate_limit_writes, "
        "created_at, revoked_at "
        "FROM api_keys WHERE owner_id = $1 ORDER BY created_at DESC",
        owner_id,
    )


async def create_tenant(
    conn: asyncpg.Connection,
    tenant_id: UUID,
    label: str = "",
) -> bool:
    """Create a tenant. Idempotent. Returns True if it was created now."""
    status = await conn.execute(
        "INSERT INTO tenants (id, label) VALUES ($1, $2) ON CONFLICT (id) DO NOTHING",
        tenant_id,
        label,
    )
    return _parse_count(status) == 1


async def tenant_exists(conn: asyncpg.Connection, tenant_id: UUID) -> bool:
    return bool(await conn.fetchval("SELECT 1 FROM tenants WHERE id = $1", tenant_id))


async def get_owner_tenant(conn: asyncpg.Connection, owner_id: UUID) -> UUID | None:
    return await conn.fetchval("SELECT tenant_id FROM owners WHERE id = $1", owner_id)


async def create_owner(
    conn: asyncpg.Connection,
    owner_id: UUID,
    label: str,
    tenant_id: UUID | None = None,
) -> UUID:
    """Create an owner. Idempotent. Returns the owner's tenant.

    Without tenant_id the owner gets a tenant of its own (id = owner id).
    An existing owner keeps its tenant; callers compare the returned tenant
    with the one they asked for.
    """
    if tenant_id is None:
        tenant_id = owner_id
        await create_tenant(conn, tenant_id, label)
    await conn.execute(
        "INSERT INTO owners (id, label, tenant_id) VALUES ($1, $2, $3) "
        "ON CONFLICT (id) DO NOTHING",
        owner_id,
        label,
        tenant_id,
    )
    return await get_owner_tenant(conn, owner_id)


_SET_LOCAL = (
    "SELECT set_config('app.owner_id', $1, true), "
    "set_config('app.tenant_id', $2, true), "
    "set_config('app.key_scope', $3, true), "
    "set_config('app.move_from_tenant', $4, true)"
)


class OwnerMoveRefused(Exception):
    """The owner can't move: derived data links it to owners it would leave."""


async def move_owner(
    conn: asyncpg.Connection,
    owner_id: UUID,
    new_tenant_id: UUID,
) -> dict:
    """Move an owner and all its rows into another tenant.

    Must run inside a transaction (the settings are transaction-local).
    Returns counts and the hashes of the owner's keys, whose auth cache
    entries the caller must drop.
    """
    old_tenant = await conn.fetchval(
        "SELECT tenant_id FROM owners WHERE id = $1 FOR UPDATE", owner_id
    )
    if old_tenant is None:
        raise LookupError("owner not found")
    if old_tenant == new_tenant_id:
        return {"moved": False, "nodes": 0, "edges": 0, "derivations": 0, "key_hashes": []}

    # Refuse while derived data links this owner to owners staying behind:
    # no aggregate may span two tenants. Read the old tenant's provenance.
    await conn.execute(_SET_LOCAL, str(owner_id), str(old_tenant), "tenant", "")
    links = await conn.fetchval(
        "SELECT count(*) FROM derivations "
        "WHERE (owner_id = $1 AND source_owner_id <> $1) "
        "   OR (source_owner_id = $1 AND owner_id <> $1)",
        owner_id,
    )
    if links:
        raise OwnerMoveRefused(f"{links} derivation links to other owners")

    await conn.execute(
        "UPDATE owners SET tenant_id = $2 WHERE id = $1", owner_id, new_tenant_id
    )
    await conn.execute(
        _SET_LOCAL, str(owner_id), str(new_tenant_id), "owner", str(old_tenant)
    )
    nodes = _parse_count(await conn.execute(
        "UPDATE memory_nodes SET tenant_id = $2 WHERE owner_id = $1", owner_id, new_tenant_id
    ))
    edges = _parse_count(await conn.execute(
        "UPDATE edges SET tenant_id = $2 WHERE owner_id = $1", owner_id, new_tenant_id
    ))
    derivations = _parse_count(await conn.execute(
        "UPDATE derivations SET tenant_id = $2 WHERE owner_id = $1", owner_id, new_tenant_id
    ))
    left = await conn.fetchval(
        "SELECT (SELECT count(*) FROM memory_nodes WHERE owner_id = $1 AND tenant_id <> $2)"
        " + (SELECT count(*) FROM edges WHERE owner_id = $1 AND tenant_id <> $2)",
        owner_id, new_tenant_id,
    )
    if left:
        raise RuntimeError(f"move incomplete: {left} rows still in the old tenant")
    await conn.execute(_SET_LOCAL, "", "", "", "")

    # Tenant-wide keys belong to a tenant; they don't follow the owner.
    await conn.execute(
        "UPDATE api_keys SET revoked_at = NOW() "
        "WHERE owner_id = $1 AND scope = 'tenant' AND revoked_at IS NULL",
        owner_id,
    )
    key_hashes = [r["key_hash"] for r in await conn.fetch(
        "SELECT key_hash FROM api_keys WHERE owner_id = $1", owner_id
    )]
    return {
        "moved": True,
        "from_tenant": old_tenant,
        "nodes": nodes,
        "edges": edges,
        "derivations": derivations,
        "key_hashes": key_hashes,
    }


async def delete_owner(conn: asyncpg.Connection, owner_id: UUID) -> dict:
    """Hard-delete an owner: its memories, edges, provenance, keys, and itself.

    Must run inside a transaction. Returns counts, the derived nodes of other
    owners that listed this owner as a source (their provenance rows go
    with it), and the key hashes whose auth cache entries must be dropped.
    """
    tenant = await conn.fetchval(
        "SELECT tenant_id FROM owners WHERE id = $1 FOR UPDATE", owner_id
    )
    if tenant is None:
        raise LookupError("owner not found")
    await conn.execute(_SET_LOCAL, str(owner_id), str(tenant), "owner", "")

    affected = [r["derived_node_id"] for r in await conn.fetch(
        "SELECT derived_node_id FROM derivations "
        "WHERE source_owner_id = $1 AND owner_id <> $1",
        owner_id,
    )]
    edges = _parse_count(await conn.execute("DELETE FROM edges WHERE owner_id = $1", owner_id))
    await conn.execute("DELETE FROM derivations WHERE owner_id = $1", owner_id)
    nodes = _parse_count(
        await conn.execute("DELETE FROM memory_nodes WHERE owner_id = $1", owner_id)
    )
    key_hashes = [r["key_hash"] for r in await conn.fetch(
        "DELETE FROM api_keys WHERE owner_id = $1 RETURNING key_hash", owner_id
    )]
    # Remaining provenance rows naming this owner as a source belong to other
    # owners; the foreign key's ON DELETE CASCADE removes them with the owner.
    await conn.execute("DELETE FROM owners WHERE id = $1", owner_id)
    await conn.execute(_SET_LOCAL, "", "", "", "")
    return {
        "deleted_nodes": nodes,
        "deleted_edges": edges,
        "affected_derived_nodes": affected,
        "key_hashes": key_hashes,
    }


async def set_owner_frozen(
    conn: asyncpg.Connection, owner_id: UUID, frozen: bool
) -> datetime | None:
    """Freeze or unfreeze an owner. Returns frozen_at (None when unfrozen).

    Freezing keeps an existing frozen_at, so repeating it is harmless.
    Raises LookupError if the owner doesn't exist.
    """
    row = await conn.fetchrow(
        "UPDATE owners SET frozen_at = CASE WHEN $2 THEN COALESCE(frozen_at, now()) END "
        "WHERE id = $1 RETURNING frozen_at",
        owner_id, frozen,
    )
    if row is None:
        raise LookupError(owner_id)
    return row["frozen_at"]


async def get_all_owner_ids(
    conn: asyncpg.Connection,
) -> list[UUID]:
    """Fetch all owner IDs."""
    rows = await conn.fetch("SELECT id FROM owners")
    return [row["id"] for row in rows]


def _parse_count(result: str) -> int:
    try:
        return int(result.split()[-1])
    except (ValueError, IndexError):
        return 0
