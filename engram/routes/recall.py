"""POST /v1/recall endpoint."""

from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, Query, Request

from engram.auth import get_principal_dep
from engram.core.db import Principal
from engram.core.errors import EngramError
from engram.models import RecallRequest
from engram.services.read import recall_across_owners, recall_memories
from engram.core.tracing import TraceCollector, set_trace

logger = structlog.get_logger()

router = APIRouter(prefix="/v1")


@router.post("/recall")
async def recall(
    body: RecallRequest,
    request: Request,
    principal: Principal = Depends(get_principal_dep),  # noqa: B008
    trace: bool = Query(default=False),
) -> dict:
    owner_id: UUID = principal.owner_id
    owners = await _tenant_owners(request, principal, body)
    tc = None
    if trace:
        tc = TraceCollector(body.cue)
        set_trace(tc)

    try:
        if owners is not None:
            result = await recall_across_owners(
                request.app.state.db, owner_id, owners, body.cue,
                top_k=body.top_k,
                min_convergence=body.min_convergence,
                include_edges=body.include_edges,
                metadata_type=body.metadata_type,
                exclude_types=body.exclude_types,
                session_id=body.session_id,
                axis_weights=body.axis_weights,
                time_window_hours=body.time_window_hours,
                source_types=body.source_types,
                settle=body.settle,
            )
        else:
            result = await recall_memories(
                db_pool=request.app.state.db,
                owner_id=owner_id,
                cue=body.cue,
                top_k=body.top_k,
                min_convergence=body.min_convergence,
                include_edges=body.include_edges,
                metadata_type=body.metadata_type,
                exclude_types=body.exclude_types,
                session_id=body.session_id,
                axis_weights=body.axis_weights,
                time_window_hours=body.time_window_hours,
                source_types=body.source_types,
                settle=body.settle,
                sequence_mode=body.sequence_mode,
            )
    finally:
        set_trace(None)

    if trace and tc:
        data = result.model_dump(mode="json")
        data["trace"] = tc.finish()
        return {"data": data}

    return {"data": result}


async def _tenant_owners(
    request: Request, principal: Principal, body: RecallRequest
) -> list[UUID] | None:
    """Owners for a tenant-wide recall, or None for a normal recall."""
    if not body.all_owners and not body.owner_ids:
        return None
    if principal.scope != "tenant":
        raise EngramError(
            "FORBIDDEN", "Recall across owners requires a tenant-scoped key", 403
        )
    async with request.app.state.db.acquire() as conn:
        rows = await conn.fetch(
            "SELECT id FROM owners WHERE tenant_id = $1 ORDER BY id", principal.tenant_id
        )
    in_tenant = [r["id"] for r in rows]
    if body.all_owners:
        return in_tenant
    wanted = list(dict.fromkeys(body.owner_ids))
    if set(wanted) - set(in_tenant):
        raise EngramError("INVALID_INPUT", "owner_ids must be owners in this tenant", 400)
    return wanted
