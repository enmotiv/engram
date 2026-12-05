"""Reconsolidation on recall is off by default and can be switched on."""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest


def test_reconsolidation_flag_defaults_off():
    from engram.config import Settings

    assert Settings.model_fields["engram_flag_reconsolidation"].default is False


@pytest.mark.parametrize("flag_on", [True, False])
async def test_reconsolidation_flag(flag_on, enable_flag, disable_flag):
    from engram.models import MemoryNode
    from engram.services import read

    (enable_flag if flag_on else disable_flag)("engram_flag_reconsolidation")
    owner, nid = uuid4(), uuid4()
    now = datetime.now(timezone.utc)
    node = MemoryNode(
        id=nid, owner_id=owner, content="x", content_hash="0" * 64,
        created_at=now, last_accessed=now, source_type="observation",
        embedding_model="m", embedding_dimensions=4,
    )
    cands = {nid: {"scores": {"semantic": 0.9, "sensory": 0.9},
                   "matched_axes": ["semantic", "sensory"]}}
    scored = [{"id": nid, "convergence_score": 1.8, "adjusted": 1.0,
               "dimension_scores": cands[nid]["scores"],
               "matched_axes": cands[nid]["matched_axes"], "dims_matched": 2}]

    @asynccontextmanager
    async def _conn(*_a, **_k):
        yield AsyncMock()

    recon = AsyncMock(return_value={})
    with (
        patch.object(read, "_multi_axis_search", AsyncMock(return_value=cands)),
        patch.object(read, "tenant_connection", _conn),
        patch.object(read, "_score_candidates", AsyncMock(return_value=(scored, None))),
        patch.object(read, "_spreading_activation", AsyncMock(return_value=({nid: 1.0}, []))),
        patch.object(read, "_fetch_nodes", AsyncMock(return_value={nid: node})),
        patch.object(read, "reconsolidate", recon),
        patch.object(read, "embed_six_dimensions", AsyncMock(return_value={"semantic": [0.0]})),
    ):
        result = await read.recall_memories(
            MagicMock(), owner, "cue"
        )
    assert [m.id for m in result.memories] == [str(nid)]
