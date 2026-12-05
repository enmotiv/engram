"""Link classification can be switched off: no memory text reaches the LLM."""

from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from engram.config import settings
from engram.services import dreamer, embedding, write


def test_on_by_default():
    assert type(settings).model_fields["engram_flag_link_classification"].default is True


@pytest.mark.asyncio
async def test_off_skips_the_job_before_reading_memories(monkeypatch):
    monkeypatch.setattr(settings, "engram_flag_link_classification", False)
    pool = MagicMock()
    with patch.object(dreamer, "tenant_connection", side_effect=AssertionError("must not read")):
        stats = await dreamer.process_new_memories(pool, uuid4())
    assert stats["skipped"] == "link classification off"
    assert stats["edges_created"] == 0


@pytest.mark.asyncio
async def test_off_enqueues_nothing_on_write(monkeypatch):
    monkeypatch.setattr(settings, "engram_flag_link_classification", False)
    with patch("arq.create_pool", AsyncMock(side_effect=AssertionError("must not enqueue"))):
        await write._enqueue_classification(str(uuid4()))


@pytest.mark.asyncio
async def test_off_refuses_the_model_call(monkeypatch):
    monkeypatch.setattr(settings, "engram_flag_link_classification", False)
    with pytest.raises(embedding.LinkClassificationDisabled):
        await embedding.llm_classify("A: one\nB: two")
