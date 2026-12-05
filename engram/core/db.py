"""Database connection pool and RLS helper."""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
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


@asynccontextmanager
async def tenant_connection(
    pool: Pool, owner_id: str | UUID
) -> AsyncIterator[asyncpg.Connection]:
    """Acquire a connection with RLS context set. Use this everywhere."""
    # Validate as UUID to prevent injection in SET statement
    safe_id = str(UUID(str(owner_id)))
    async with pool.acquire() as conn:
        await conn.execute(f"SET app.owner_id = '{safe_id}'")
        try:
            yield conn
        finally:
            with contextlib.suppress(Exception):
                await conn.execute("RESET app.owner_id")


ITERATIVE_SCAN_MODES = ("relaxed_order", "strict_order", "off")
_MIN_ITERATIVE_SCAN_VERSION = (0, 8, 0)


def _version_tuple(version: str) -> tuple[int, ...]:
    parts = []
    for p in version.split("."):
        digits = "".join(ch for ch in p if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def iterative_scan_supported(pgvector_version: str | None) -> bool:
    """pgvector added hnsw.iterative_scan in 0.8.0."""
    if not pgvector_version:
        return False
    return _version_tuple(pgvector_version) >= _MIN_ITERATIVE_SCAN_VERSION


async def resolve_iterative_scan(pool: asyncpg.Pool, mode: str) -> str:
    """Return the iterative scan mode to use, or "off" if unsupported."""
    if mode not in ITERATIVE_SCAN_MODES:
        raise ValueError(f"engram_vector_iterative_scan must be one of {ITERATIVE_SCAN_MODES}")
    if mode == "off":
        return mode
    async with pool.acquire() as conn:
        version = await conn.fetchval(
            "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
        )
    return mode if iterative_scan_supported(version) else "off"


async def set_iterative_scan(conn: asyncpg.Connection, mode: str) -> None:
    """Keep scanning the HNSW index until enough rows survive the filters.

    Call inside a transaction: the setting lasts until it ends. "off" leaves
    the server default.
    """
    if mode in ("relaxed_order", "strict_order"):
        await conn.execute(f"SET LOCAL hnsw.iterative_scan = {mode}")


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
