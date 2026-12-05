"""Switches for spreading activation and edge decay (on by default)."""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4


def test_core_mechanism_flags_default_on():
    from engram.config import Settings

    for name in (
        "engram_flag_spreading_activation",
        "engram_flag_edge_decay",
    ):
        assert Settings.model_fields[name].default is True, name


def _seed():
    return {"id": uuid4(), "adjusted": 0.8, "matched_axes": ["semantic"]}


async def test_spreading_off_returns_seeds_only(disable_flag):
    from engram.services import read

    disable_flag("engram_flag_spreading_activation")
    seed = _seed()
    with patch.object(read.edge_repo, "fetch_edges_for_nodes", AsyncMock()) as fetch:
        amap, rows = await read._spreading_activation(AsyncMock(), [seed], uuid4())
    assert amap == {seed["id"]: 0.8}
    assert rows == []
    fetch.assert_not_called()


async def test_spreading_on_loads_edges(enable_flag):
    from engram.services import read

    enable_flag("engram_flag_spreading_activation")
    with patch.object(
        read.edge_repo, "fetch_edges_for_nodes", AsyncMock(return_value=[])
    ) as fetch:
        await read._spreading_activation(AsyncMock(), [_seed()], uuid4())
    fetch.assert_called_once()


async def test_edge_decay_flag_off_skips_jobs(disable_flag):
    from engram.services import dreamer

    disable_flag("engram_flag_edge_decay")
    pool = MagicMock()
    assert await dreamer.decay_edge_weights(pool, uuid4()) == 0
    assert await dreamer.prune_edges(pool, uuid4()) == 0
    pool.acquire.assert_not_called()


async def test_edge_decay_flag_on_runs_jobs(enable_flag):
    from engram.services import dreamer

    enable_flag("engram_flag_edge_decay")

    @asynccontextmanager
    async def _conn(*_a, **_k):
        yield AsyncMock()

    with (
        patch.object(dreamer, "tenant_connection", _conn),
        patch.object(dreamer.edge_repo, "decay_weights", AsyncMock(return_value=3)),
        patch.object(dreamer.edge_repo, "prune_weak", AsyncMock(return_value=2)),
    ):
        assert await dreamer.decay_edge_weights(MagicMock(), uuid4()) == 3
        assert await dreamer.prune_edges(MagicMock(), uuid4()) == 2
