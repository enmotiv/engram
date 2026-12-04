"""Admin endpoints: API key management, settings health, Dreamer triggers."""

from __future__ import annotations

import hmac
from typing import Literal
from uuid import UUID

import structlog
from fastapi import APIRouter, Header, Request
from pydantic import BaseModel, Field

from engram.config import settings
from engram.core.errors import EngramError

logger = structlog.get_logger()

router = APIRouter(prefix="/v1/admin")


def _verify_admin(secret: str) -> None:
    """Verify admin secret. Raises EngramError if invalid."""
    if not settings.engram_admin_secret:
        raise EngramError(
            "UNAUTHORIZED",
            "Admin secret not configured. Set ENGRAM_ADMIN_SECRET.",
            401,
        )
    if not hmac.compare_digest(secret.encode(), settings.engram_admin_secret.encode()):
        raise EngramError("UNAUTHORIZED", "Invalid admin secret", 401)


# --- Provision (owner + key in one call) ---


class ProvisionRequest(BaseModel):
    owner_id: UUID
    label: str = ""
    # Omit to give the owner a tenant of its own.
    tenant_id: UUID | None = None


@router.post("/provision", status_code=201)
async def provision_owner(
    body: ProvisionRequest,
    request: Request,
    x_admin_secret: str = Header(...),
) -> dict:
    """Create owner + API key in one call. Idempotent for owner (ON CONFLICT)."""
    _verify_admin(x_admin_secret)

    from engram.repositories.owner_repo import create_api_key, create_owner

    from engram.repositories.owner_repo import tenant_exists

    db = request.app.state.db
    async with db.acquire() as conn, conn.transaction():
        if body.tenant_id is not None and not await tenant_exists(conn, body.tenant_id):
            raise EngramError("NOT_FOUND", "Tenant not found", 404)
        tenant_id = await create_owner(
            conn, owner_id=body.owner_id, label=body.label, tenant_id=body.tenant_id
        )
        if body.tenant_id is not None and tenant_id != body.tenant_id:
            raise EngramError(
                "CONFLICT",
                "Owner already exists in another tenant; use the move operation",
                409,
            )
        raw_key, key_id = await create_api_key(
            conn,
            owner_id=body.owner_id,
            label=body.label,
            rate_limit_reads=settings.engram_default_rate_limit_reads,
            rate_limit_writes=settings.engram_default_rate_limit_writes,
        )

    return {
        "data": {
            "owner_id": str(body.owner_id),
            "tenant_id": str(tenant_id),
            "api_key": raw_key,
            "key_id": str(key_id),
        }
    }


# --- API Key Management ---


class CreateKeyRequest(BaseModel):
    owner_id: UUID
    label: str = ""
    # Defaults are None — resolved from settings at request time so
    # env var changes take effect without restarting the key creation path.
    rate_limit_reads: int | None = Field(default=None, ge=1)
    rate_limit_writes: int | None = Field(default=None, ge=1)
    # "tenant": the key may also read the other owners in its owner's
    # tenant. It still writes only as its own owner.
    scope: Literal["owner", "tenant"] = "owner"


@router.post("/keys", status_code=201)
async def create_api_key(
    body: CreateKeyRequest,
    request: Request,
    x_admin_secret: str = Header(...),
) -> dict:
    """Create a new API key for an owner. Returns the raw key ONCE."""
    _verify_admin(x_admin_secret)

    from engram.repositories.owner_repo import create_api_key

    # Resolve rate limit defaults from settings if not explicitly provided
    reads = body.rate_limit_reads or settings.engram_default_rate_limit_reads
    writes = body.rate_limit_writes or settings.engram_default_rate_limit_writes

    from engram.repositories.owner_repo import get_owner_tenant

    db = request.app.state.db
    async with db.acquire() as conn:
        if await get_owner_tenant(conn, body.owner_id) is None:
            raise EngramError("NOT_FOUND", "Owner not found", 404)
        raw_key, key_id = await create_api_key(
            conn,
            owner_id=body.owner_id,
            label=body.label,
            rate_limit_reads=reads,
            rate_limit_writes=writes,
            scope=body.scope,
        )

    return {
        "data": {
            "api_key": raw_key,
            "key_id": str(key_id),
            "owner_id": str(body.owner_id),
            "label": body.label,
            "scope": body.scope,
        }
    }


@router.get("/keys/{owner_id}")
async def list_api_keys(
    owner_id: UUID,
    request: Request,
    x_admin_secret: str = Header(...),
) -> dict:
    """List API keys for an owner (metadata only, never the raw key)."""
    _verify_admin(x_admin_secret)

    from engram.repositories.owner_repo import list_api_keys

    db = request.app.state.db
    async with db.acquire() as conn:
        rows = await list_api_keys(conn, owner_id)

    keys = [
        {
            "id": str(row["id"]),
            "label": row["label"],
            "scope": row["scope"],
            "rate_limit_reads": row["rate_limit_reads"],
            "rate_limit_writes": row["rate_limit_writes"],
            "created_at": row["created_at"].isoformat(),
            "revoked": row["revoked_at"] is not None,
        }
        for row in rows
    ]
    return {"data": {"keys": keys}}


@router.delete("/keys/{owner_id}/{key_id}")
async def revoke_api_key(
    owner_id: UUID,
    key_id: UUID,
    request: Request,
    x_admin_secret: str = Header(...),
) -> dict:
    """Revoke an API key."""
    _verify_admin(x_admin_secret)

    from engram.auth.api_keys import invalidate_auth_cache
    from engram.repositories.owner_repo import revoke_api_key

    db = request.app.state.db
    async with db.acquire() as conn:
        key_hash = await revoke_api_key(conn, key_id, owner_id)

    if not key_hash:
        raise EngramError("NOT_FOUND", "API key not found or already revoked", 404)

    # Drop the cached auth result so the key stops working immediately,
    # rather than after the auth cache TTL.
    await invalidate_auth_cache(getattr(request.app.state, "redis", None), key_hash)

    return {"data": {"key_id": str(key_id), "revoked": True}}


# --- Tenants and owners ---


class CreateTenantRequest(BaseModel):
    tenant_id: UUID
    label: str = ""


@router.post("/tenants", status_code=201)
async def create_tenant_route(
    body: CreateTenantRequest,
    request: Request,
    x_admin_secret: str = Header(...),
) -> dict:
    """Create a tenant. Idempotent."""
    _verify_admin(x_admin_secret)

    from engram.repositories.owner_repo import create_tenant

    async with request.app.state.db.acquire() as conn:
        created = await create_tenant(conn, body.tenant_id, body.label)
    return {"data": {"tenant_id": str(body.tenant_id), "created": created}}


class MoveOwnerRequest(BaseModel):
    tenant_id: UUID


@router.post("/owners/{owner_id}/move")
async def move_owner_route(
    owner_id: UUID,
    body: MoveOwnerRequest,
    request: Request,
    x_admin_secret: str = Header(...),
) -> dict:
    """Move an owner, with its memories, edges and provenance, to another tenant.

    One transaction. Revokes the owner's tenant-scoped keys. Refused (409)
    while derived data links the owner to owners in its current tenant.
    """
    _verify_admin(x_admin_secret)

    from engram.auth.api_keys import invalidate_auth_cache
    from engram.repositories.owner_repo import OwnerMoveRefused, move_owner, tenant_exists

    db = request.app.state.db
    try:
        async with db.acquire() as conn, conn.transaction():
            if not await tenant_exists(conn, body.tenant_id):
                raise EngramError("NOT_FOUND", "Tenant not found", 404)
            result = await move_owner(conn, owner_id, body.tenant_id)
    except LookupError:
        raise EngramError("NOT_FOUND", "Owner not found", 404) from None
    except OwnerMoveRefused as exc:
        raise EngramError("CONFLICT", f"Owner can't move: {exc}", 409) from None

    redis = getattr(request.app.state, "redis", None)
    for key_hash in result.pop("key_hashes"):
        await invalidate_auth_cache(redis, key_hash)
    if "from_tenant" in result:
        result["from_tenant"] = str(result["from_tenant"])
    logger.info("owner.moved", owner_id=str(owner_id), **{
        k: v for k, v in result.items() if k in ("nodes", "edges", "derivations")
    })
    return {"data": {"owner_id": str(owner_id), "tenant_id": str(body.tenant_id), **result}}


@router.post("/owners/{owner_id}/freeze")
async def freeze_owner_route(
    owner_id: UUID,
    request: Request,
    x_admin_secret: str = Header(...),
) -> dict:
    """Freeze an owner: background jobs leave its memories and edges as they are.

    Reads still work. Keys are not revoked; revoke them to stop new writes.
    """
    return await _set_frozen(owner_id, request, x_admin_secret, frozen=True)


@router.post("/owners/{owner_id}/unfreeze")
async def unfreeze_owner_route(
    owner_id: UUID,
    request: Request,
    x_admin_secret: str = Header(...),
) -> dict:
    """Unfreeze an owner, so background jobs process it again."""
    return await _set_frozen(owner_id, request, x_admin_secret, frozen=False)


async def _set_frozen(
    owner_id: UUID, request: Request, x_admin_secret: str, *, frozen: bool
) -> dict:
    _verify_admin(x_admin_secret)

    from engram.repositories.owner_repo import set_owner_frozen

    try:
        async with request.app.state.db.acquire() as conn:
            frozen_at = await set_owner_frozen(conn, owner_id, frozen)
    except LookupError:
        raise EngramError("NOT_FOUND", "Owner not found", 404) from None
    logger.info("owner.frozen" if frozen else "owner.unfrozen", owner_id=str(owner_id))
    return {"data": {
        "owner_id": str(owner_id),
        "frozen_at": frozen_at.isoformat() if frozen_at else None,
    }}


@router.delete("/owners/{owner_id}")
async def delete_owner_route(
    owner_id: UUID,
    request: Request,
    x_admin_secret: str = Header(...),
) -> dict:
    """Hard-delete an owner and everything it owns.

    Returns the derived nodes of other owners that listed this owner as a
    source. Their provenance rows naming this owner are removed; what to do
    with the nodes themselves is the caller's decision.
    """
    _verify_admin(x_admin_secret)

    from engram.auth.api_keys import invalidate_auth_cache
    from engram.repositories.owner_repo import delete_owner

    db = request.app.state.db
    try:
        async with db.acquire() as conn, conn.transaction():
            result = await delete_owner(conn, owner_id)
    except LookupError:
        raise EngramError("NOT_FOUND", "Owner not found", 404) from None

    redis = getattr(request.app.state, "redis", None)
    for key_hash in result.pop("key_hashes"):
        await invalidate_auth_cache(redis, key_hash)
    logger.info(
        "owner.deleted", owner_id=str(owner_id),
        nodes=result["deleted_nodes"], edges=result["deleted_edges"],
    )
    return {"data": {
        "owner_id": str(owner_id),
        "deleted_nodes": result["deleted_nodes"],
        "deleted_edges": result["deleted_edges"],
        "affected_derived_nodes": [str(n) for n in result["affected_derived_nodes"]],
    }}


# --- Settings Health ---


@router.get("/settings")
async def settings_health(
    request: Request,
    x_admin_secret: str = Header(...),
) -> dict:
    """Show which settings are configured (without revealing values)."""
    _verify_admin(x_admin_secret)

    return {
        "data": {
            "openrouter_api_key": "configured" if settings.openrouter_api_key else "missing",
            "openrouter_base_url": settings.openrouter_base_url,
            "database_url": "configured" if settings.database_url else "missing",
            "redis_url": "configured" if settings.redis_url else "missing",
            "engram_admin_secret": "configured" if settings.engram_admin_secret else "not set",
            "engram_embedding_model": settings.engram_embedding_model,
            "engram_embedding_dimensions": settings.engram_embedding_dimensions,
            "engram_llm_model": settings.engram_llm_model,
            "engram_log_level": settings.engram_log_level,
            "engram_extensions": settings.engram_extensions or "(none)",
            "engram_retrieval_exclude_tags": settings.engram_retrieval_exclude_tags or "(none)",
        }
    }
