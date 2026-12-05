"""Shared fixtures for Engram test suite."""

import asyncio
import hashlib
import math
import os
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import httpx
import pytest
import pytest_asyncio

MIGRATIONS_DIR = Path(__file__).parent.parent / "migrations"
TEST_DB_URL = os.environ.get("TEST_DATABASE_URL")


# --- No outbound network ---


class NetworkBlockedError(RuntimeError):
    """A test tried to reach a host other than this machine."""


_LOCAL_NAMES = {"localhost", "localhost.localdomain", "ip6-localhost"}


def _is_local(host) -> bool:
    import ipaddress

    if host is None or host in ("", b""):
        return True  # wildcard bind / unspecified
    if isinstance(host, bytes):
        host = host.decode(errors="replace")
    host = host.split("%", 1)[0].strip("[]").lower()
    if host in _LOCAL_NAMES:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@pytest.fixture(scope="session", autouse=True)
def block_outbound_network():
    """Refuse every connection that isn't to localhost or a unix socket.

    Holds regardless of environment (e.g. a real provider key): name lookups
    and connects to any other host raise NetworkBlockedError naming it.
    """
    import socket

    real_getaddrinfo = socket.getaddrinfo
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

    def _check_address(sock, address) -> None:
        if sock.family == getattr(socket, "AF_UNIX", object()):
            return
        host = address[0] if isinstance(address, tuple) else address
        if not _is_local(host):
            raise NetworkBlockedError(f"tests may not connect to {host!r} (only localhost)")

    def guarded_getaddrinfo(host, *args, **kwargs):
        if not _is_local(host):
            raise NetworkBlockedError(f"tests may not resolve or reach {host!r} (only localhost)")
        return real_getaddrinfo(host, *args, **kwargs)

    def guarded_connect(self, address):
        _check_address(self, address)
        return real_connect(self, address)

    def guarded_connect_ex(self, address):
        _check_address(self, address)
        return real_connect_ex(self, address)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(socket, "getaddrinfo", guarded_getaddrinfo)
        mp.setattr(socket.socket, "connect", guarded_connect)
        mp.setattr(socket.socket, "connect_ex", guarded_connect_ex)
        yield


# --- Feature flag helpers ---


@pytest.fixture
def enable_flag(monkeypatch):
    """Helper to enable a feature flag for a single test.

    Patches the settings object referenced by all service modules,
    even if engram.config was reloaded by a prior test.
    """
    def _enable(flag_name: str):
        import engram.config
        monkeypatch.setattr(engram.config.settings, flag_name, True)
        # Also patch settings in service modules that may have imported
        # the old settings object before a reload
        for mod_path in [
            "engram.services.read",
            "engram.services.reconsolidation",
            "engram.services.dreamer",
            "engram.repositories.memory_repo",
            "engram.repositories.edge_repo",
        ]:
            import sys
            mod = sys.modules.get(mod_path)
            if mod and hasattr(mod, "settings"):
                monkeypatch.setattr(mod.settings, flag_name, True)
    return _enable


@pytest.fixture
def disable_flag(monkeypatch):
    """Helper to explicitly disable a feature flag for a single test."""
    def _disable(flag_name: str):
        import engram.config
        monkeypatch.setattr(engram.config.settings, flag_name, False)
        for mod_path in [
            "engram.services.read",
            "engram.services.reconsolidation",
            "engram.services.dreamer",
            "engram.repositories.memory_repo",
            "engram.repositories.edge_repo",
        ]:
            import sys
            mod = sys.modules.get(mod_path)
            if mod and hasattr(mod, "settings"):
                monkeypatch.setattr(mod.settings, flag_name, False)
    return _disable


# --- Helpers ---


def _make_vector(seed: float, dims: int = 1024) -> list[float]:
    """Generate a deterministic L2-normalized vector from a seed value."""
    vec = [math.sin(seed * (i + 1) + i * 0.1) for i in range(dims)]
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm > 0 else vec


async def insert_owner(conn, owner_id, label: str, tenant_id=None) -> None:
    """Insert an owner, in its own tenant unless tenant_id is given."""
    tenant_id = tenant_id or owner_id
    await conn.execute(
        "INSERT INTO tenants (id, label) VALUES ($1, $2) ON CONFLICT (id) DO NOTHING",
        tenant_id,
        label,
    )
    await conn.execute(
        "INSERT INTO owners (id, label, tenant_id) VALUES ($1, $2, $3)",
        owner_id,
        label,
        tenant_id,
    )


def auth_headers(raw_key: str) -> dict[str, str]:
    """Build Authorization header from a raw API key."""
    return {"Authorization": f"Bearer {raw_key}"}


# --- Session-scoped event loop (required for session-scoped async fixtures) ---


@pytest.fixture(scope="session")
def event_loop():
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


# --- Database fixtures (session-scoped, skip if no TEST_DATABASE_URL) ---


@pytest_asyncio.fixture(scope="session")
async def db_pool():
    """Create a test database pool and apply migrations."""
    if not TEST_DB_URL:
        pytest.skip("TEST_DATABASE_URL not set")

    import asyncpg
    from pgvector.asyncpg import register_vector

    async def _init(conn: asyncpg.Connection) -> None:
        await register_vector(conn)

    pool = await asyncpg.create_pool(
        TEST_DB_URL, min_size=2, max_size=5, init=_init
    )

    # Clean slate + apply migrations
    async with pool.acquire() as conn:
        await conn.execute("DROP TABLE IF EXISTS derivations CASCADE")
        await conn.execute("DROP TABLE IF EXISTS api_keys CASCADE")
        await conn.execute("DROP TABLE IF EXISTS edges CASCADE")
        await conn.execute("DROP TABLE IF EXISTS memory_nodes CASCADE")
        await conn.execute("DROP TABLE IF EXISTS owners CASCADE")
        await conn.execute("DROP TABLE IF EXISTS tenants CASCADE")
        for sql_file in sorted(MIGRATIONS_DIR.glob("*.sql")):
            await conn.execute(sql_file.read_text())

    yield pool

    # Teardown
    async with pool.acquire() as conn:
        await conn.execute("DROP TABLE IF EXISTS derivations CASCADE")
        await conn.execute("DROP TABLE IF EXISTS api_keys CASCADE")
        await conn.execute("DROP TABLE IF EXISTS edges CASCADE")
        await conn.execute("DROP TABLE IF EXISTS memory_nodes CASCADE")
        await conn.execute("DROP TABLE IF EXISTS owners CASCADE")
        await conn.execute("DROP TABLE IF EXISTS tenants CASCADE")
    await pool.close()


@pytest_asyncio.fixture(scope="session")
async def owner_a(db_pool):
    """Create test owner A with an API key. Returns (owner_id, raw_api_key)."""
    owner_id = uuid4()
    raw_key = f"test_key_a_{uuid4().hex[:16]}"
    key_hash = hashlib.sha256(raw_key.encode()).hexdigest()

    async with db_pool.acquire() as conn:
        await insert_owner(conn, owner_id, "Test Owner A")
        await conn.execute(
            "INSERT INTO api_keys (owner_id, key_hash, label) "
            "VALUES ($1, $2, $3)",
            owner_id,
            key_hash,
            "test-a",
        )

    return owner_id, raw_key


@pytest_asyncio.fixture(scope="session")
async def owner_b(db_pool):
    """Create test owner B with an API key. Returns (owner_id, raw_api_key)."""
    owner_id = uuid4()
    raw_key = f"test_key_b_{uuid4().hex[:16]}"
    key_hash = hashlib.sha256(raw_key.encode()).hexdigest()

    async with db_pool.acquire() as conn:
        await insert_owner(conn, owner_id, "Test Owner B")
        await conn.execute(
            "INSERT INTO api_keys (owner_id, key_hash, label) "
            "VALUES ($1, $2, $3)",
            owner_id,
            key_hash,
            "test-b",
        )

    return owner_id, raw_key


@pytest_asyncio.fixture(scope="session")
async def owner_c(db_pool):
    """Create test owner C with an API key. Never seeded — used for empty-DB tests."""
    owner_id = uuid4()
    raw_key = f"test_key_c_{uuid4().hex[:16]}"
    key_hash = hashlib.sha256(raw_key.encode()).hexdigest()

    async with db_pool.acquire() as conn:
        await insert_owner(conn, owner_id, "Test Owner C")
        await conn.execute(
            "INSERT INTO api_keys (owner_id, key_hash, label) "
            "VALUES ($1, $2, $3)",
            owner_id,
            key_hash,
            "test-c",
        )

    return owner_id, raw_key


# --- Mock fixtures ---


def _mock_embed_fn():
    """Create a mock embed_six_dimensions that returns deterministic vectors."""
    from engram.models import AXES

    async def _embed(content: str) -> dict[str, list[float]]:
        h = hash(content) % 10000
        return {
            axis: _make_vector(h + i * 100) for i, axis in enumerate(AXES)
        }

    return _embed


@pytest.fixture(autouse=True)
def mock_embeddings():
    """Mock all OpenRouter calls for every test."""
    mock_embed = _mock_embed_fn()

    mock_client = MagicMock()
    mock_client.models.list = AsyncMock(return_value=MagicMock())

    classify_json = (
        '{"temporal": [], "emotional": [], '
        '"semantic": [{"type": "associative", "weight": 0.7}], '
        '"sensory": [], "action": [], "procedural": []}'
    )

    with (
        patch(
            "engram.services.write.embed_six_dimensions",
            side_effect=mock_embed,
        ),
        patch(
            "engram.services.write.compute_salience",
            AsyncMock(return_value=0.5),
        ),
        patch(
            "engram.services.read.embed_six_dimensions",
            side_effect=mock_embed,
        ),
        patch(
            "engram.services.dreamer.llm_classify",
            AsyncMock(return_value=classify_json),
        ),
        patch(
            "engram.routes.health.get_client",
            return_value=mock_client,
        ),
    ):
        yield


# --- HTTP Client ---


@pytest_asyncio.fixture()
async def client(db_pool):
    """httpx AsyncClient pointed at the FastAPI app with test DB pool."""
    from engram.main import app

    app.state.db = db_pool
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test"
    ) as c:
        yield c


# --- Seeded data ---


@pytest_asyncio.fixture(scope="session")
async def seeded_memories(db_pool, owner_a):
    """Seed 5 memories for owner A. Returns list of node ID strings.

    Session-scoped, so the function-scoped mock_embeddings fixture isn't
    active here: patch the embedder for the duration of the seeding.
    """
    from engram.models import SourceType
    from engram.write_path import encode_memory

    contents = [
        "User prefers dark mode for all interfaces",
        "Meeting with team at 3pm on Fridays",
        "Favorite programming language is Python",
        "Lives in San Francisco, California",
        "Prefers window seats on long train journeys",
    ]

    owner_id, _ = owner_a
    ids = []
    with (
        patch("engram.services.write.embed_six_dimensions", side_effect=_mock_embed_fn()),
        patch("engram.services.write.compute_salience", AsyncMock(return_value=0.5)),
    ):
        for content in contents:
            result = await encode_memory(
                db_pool, owner_id, content, SourceType.CONVERSATION
            )
            if "id" in result:
                ids.append(result["id"])
    assert len(ids) == len(contents), "seeding failed"
    return ids
