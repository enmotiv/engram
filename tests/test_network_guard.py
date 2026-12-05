"""The suite must never reach a host other than this machine."""

import socket

import pytest

from tests.conftest import NetworkBlockedError


def test_resolving_a_remote_host_is_blocked():
    with pytest.raises(NetworkBlockedError, match="example.com"):
        socket.create_connection(("example.com", 443), timeout=1)


def test_connecting_to_a_remote_address_is_blocked():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(NetworkBlockedError, match="192.0.2.1"):
            s.connect(("192.0.2.1", 443))
        with pytest.raises(NetworkBlockedError, match="192.0.2.1"):
            s.connect_ex(("192.0.2.1", 443))
    finally:
        s.close()


async def test_provider_call_is_blocked_even_with_a_key(monkeypatch):
    """A real-looking key and the real provider URL still can't get out."""
    from openai import APIConnectionError, AsyncOpenAI

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-" + "0" * 64)
    client = AsyncOpenAI(
        api_key="sk-or-v1-" + "0" * 64,
        base_url="https://openrouter.ai/api/v1",
        max_retries=0,
    )
    with pytest.raises(APIConnectionError) as info:
        await client.embeddings.create(model="m", input=["x"])
    chain, exc = [], info.value
    while exc is not None:
        chain.append(exc)
        exc = exc.__cause__ or exc.__context__
    blocked = [e for e in chain if isinstance(e, NetworkBlockedError)]
    assert blocked and "openrouter.ai" in str(blocked[0])


def test_localhost_is_allowed():
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    try:
        c = socket.create_connection(srv.getsockname(), timeout=1)
        c.close()
    finally:
        srv.close()
