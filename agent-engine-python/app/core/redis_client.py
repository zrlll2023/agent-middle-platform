import logging

from redis.asyncio import Redis

from app.core.config import Settings

logger = logging.getLogger(__name__)

_redis: Redis | None = None


async def init_redis(settings: Settings) -> Redis:
    global _redis
    _redis = Redis.from_url(settings.redis_url, decode_responses=True)
    logger.info("Redis async client initialized")
    return _redis


async def close_redis() -> None:
    global _redis
    if _redis is not None:
        await _redis.aclose()
        _redis = None
        logger.info("Redis async client closed")


def get_redis() -> Redis:
    if _redis is None:
        raise RuntimeError("Redis client is not initialized")
    return _redis


async def ping_redis() -> bool:
    if _redis is None:
        return False
    try:
        return bool(await _redis.ping())
    except Exception:
        logger.exception("Redis readiness check failed")
        return False
