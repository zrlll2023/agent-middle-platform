import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from pgvector.psycopg import register_vector_async
from psycopg import AsyncConnection
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.core.config import Settings

logger = logging.getLogger(__name__)

_pool: AsyncConnectionPool | None = None


async def _configure_connection(conn: AsyncConnection) -> None:
    await register_vector_async(conn)


async def init_db_pool(settings: Settings) -> AsyncConnectionPool:
    global _pool
    _pool = AsyncConnectionPool(
        conninfo=settings.database_url,
        min_size=settings.db_pool_min_size,
        max_size=settings.db_pool_max_size,
        open=False,
        configure=_configure_connection,
        kwargs={"row_factory": dict_row},
    )
    await _pool.open(wait=False)
    logger.info("PostgreSQL async connection pool initialized")
    return _pool


async def close_db_pool() -> None:
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None
        logger.info("PostgreSQL async connection pool closed")


@asynccontextmanager
async def get_db_connection() -> AsyncIterator[AsyncConnection]:
    if _pool is None:
        raise RuntimeError("Database pool is not initialized")
    async with _pool.connection() as conn:
        yield conn


async def ping_postgres() -> bool:
    if _pool is None:
        return False
    try:
        async with _pool.connection(timeout=3.0) as conn:
            async with conn.cursor() as cur:
                await cur.execute("SELECT 1")
                return True
    except Exception:
        logger.exception("PostgreSQL readiness check failed")
        return False
