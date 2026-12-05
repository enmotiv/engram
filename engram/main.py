"""FastAPI application entry point."""

import importlib
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI
from prometheus_fastapi_instrumentator import Instrumentator

from engram.config import settings
from engram.core.db import (
    close_pool,
    get_pool,
    resolve_iterative_scan,
    validate_vector_dimensions,
)
from engram.core.middleware import CorrelationMiddleware, register_error_handlers
from engram.core.tracing import add_log_level, inject_context

_log_level = getattr(logging, settings.engram_log_level.upper(), logging.INFO)

structlog.configure(
    processors=[
        add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        inject_context,
        structlog.processors.JSONRenderer(),
    ],
    wrapper_class=structlog.make_filtering_bound_logger(_log_level),
)

logger = structlog.get_logger()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    from engram.migrations.runner import run_migrations

    logger.info("lifespan.migrations_start")
    await run_migrations()
    logger.info("lifespan.pool_start")
    app.state.db = await get_pool(settings.database_url)
    logger.info("lifespan.validate_dimensions")
    await validate_vector_dimensions(app.state.db, settings.engram_embedding_dimensions)
    logger.info("lifespan.dimensions_ok")
    requested = settings.engram_vector_iterative_scan
    settings.engram_vector_iterative_scan = await resolve_iterative_scan(app.state.db, requested)
    if settings.engram_vector_iterative_scan != requested:
        logger.warning("lifespan.iterative_scan_unavailable", requested=requested,
                       detail="pgvector < 0.8.0; vector search falls back to a plain index scan")
    else:
        logger.info("lifespan.iterative_scan", mode=requested)

    # Redis for auth cache (optional — degrades gracefully if unavailable)
    app.state.redis = None
    if settings.redis_url:
        try:
            import redis.asyncio as aioredis

            app.state.redis = aioredis.from_url(
                settings.redis_url, decode_responses=True,
            )
            await app.state.redis.ping()
            logger.info("redis.connected", url=settings.redis_url.split("@")[-1])
        except Exception as exc:
            logger.warning("redis.unavailable", error=str(exc))
            app.state.redis = None

    logger.info("lifespan.extensions_start")
    await load_extensions(app, app.state.db)
    logger.info("lifespan.ready")
    yield
    if app.state.redis:
        await app.state.redis.aclose()
    await close_pool(app.state.db)


app = FastAPI(title="Engram", version="1.0.0", lifespan=lifespan)
app.add_middleware(CorrelationMiddleware)
register_error_handlers(app)
Instrumentator().instrument(app).expose(app)


async def load_extensions(app: FastAPI, db) -> None:
    ext_str = settings.engram_extensions
    if not ext_str:
        return
    for name in ext_str.split(","):
        name = name.strip()
        if not name:
            continue
        try:
            module = importlib.import_module(name)
            await module.register(app, db)
            logger.info("extension.loaded", name=name)
        except Exception as e:
            logger.error("extension.failed", name=name, error=str(e))
            raise  # fail fast


from engram.routes import admin, edges, health, memories, recall  # noqa: E402

app.include_router(memories.router)
app.include_router(recall.router)
app.include_router(health.router)
app.include_router(edges.router)
app.include_router(admin.router)
