"""Database connection pool and RLS helper."""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from uuid import UUID

import asyncpg
from asyncpg import Pool


async def _init_connection(conn: asyncpg.Connection) -> None:
    """Register pgvector codec on each new pool connection."""
    from pgvector.asyncpg import register_vector

    await register_vector(conn)


async def get_pool(database_url: str) -> Pool:
    """Create connection pool. Called once at startup."""
    return await asyncpg.create_pool(
        database_url,
        min_size=5,
        max_size=20,
        init=_init_connection,
    )


async def close_pool(pool: Pool | None) -> None:
    """Close connection pool. Called at shutdown."""
    if pool is not None:
        await pool.close()


@dataclass(frozen=True)
class Principal:
    """Who the current request acts as, from its authenticated API key."""

    owner_id: UUID
    tenant_id: UUID
    scope: str = "owner"  # "owner" or "tenant"


# Set by authentication for the duration of a request. Never set from
# request input.
_principal: ContextVar[Principal | None] = ContextVar("engram_principal", default=None)


def set_principal(principal: Principal | None) -> None:
    _principal.set(principal)


def get_principal() -> Principal | None:
    return _principal.get()


_SET_SESSION = (
    "SELECT set_config('app.owner_id', $1, false), "
    "set_config('app.tenant_id', $2, false), "
    "set_config('app.key_scope', $3, false)"
)


@asynccontextmanager
async def tenant_connection(
    pool: Pool, owner_id: str | UUID
) -> AsyncIterator[asyncpg.Connection]:
    """Acquire a connection with RLS context set. Use this everywhere.

    owner_id is the owner whose rows the caller works with:
      * the request's own owner: the connection acts as that owner;
      * another owner, when the request's key is tenant-scoped: the
        connection still acts as the key's own owner, with read access to
        the tenant. Queries filter on owner_id; RLS keeps them inside the
        tenant and refuses every write to the other owner's rows;
      * outside a request (worker jobs): acts as owner_id in its own tenant.
    """
    target = UUID(str(owner_id))
    p = _principal.get()
    async with pool.acquire() as conn:
        if p is not None and target == p.owner_id:
            acting, tenant, scope = p.owner_id, p.tenant_id, "owner"
        elif p is not None and p.scope == "tenant":
            acting, tenant, scope = p.owner_id, p.tenant_id, "tenant"
        elif p is not None:
            raise PermissionError("owner-scoped key used for another owner")
        else:
            tenant = await conn.fetchval(
                "SELECT tenant_id FROM owners WHERE id = $1", target
            )
            if tenant is None:
                raise LookupError(f"unknown owner {target}")
            acting, scope = target, "owner"
        await conn.execute(_SET_SESSION, str(acting), str(tenant), scope)
        try:
            yield conn
        finally:
            with contextlib.suppress(Exception):
                await conn.execute(
                    "RESET app.owner_id; RESET app.tenant_id; RESET app.key_scope"
                )


async def validate_vector_dimensions(pool: asyncpg.Pool, expected_dims: int) -> None:
    """Verify DDL vector dimensions match config. Uses schema metadata.

    For hash-partitioned tables, the parent's pg_attribute may return -1
    for atttypmod. In that case, check the first child partition instead.
    """
    async with pool.acquire() as conn:
        db_dims = await conn.fetchval(
            "SELECT atttypmod FROM pg_attribute "
            "WHERE attrelid = 'memory_nodes'::regclass "
            "AND attname = 'vec_temporal'"
        )
        # Partitioned parents return -1; check first child partition
        if db_dims is not None and db_dims == -1:
            db_dims = await conn.fetchval(
                "SELECT a.atttypmod FROM pg_attribute a "
                "JOIN pg_inherits i ON a.attrelid = i.inhrelid "
                "WHERE i.inhparent = 'memory_nodes'::regclass "
                "AND a.attname = 'vec_temporal' "
                "LIMIT 1"
            )
    if db_dims is not None and db_dims > 0 and db_dims != expected_dims:
        msg = (
            f"Vector dimension mismatch: database has {db_dims}, "
            f"config has {expected_dims}. "
            "Refusing to start."
        )
        raise SystemExit(msg)
