from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.core.database import ping_postgres
from app.core.errors import ApiResponse
from app.core.redis_client import ping_redis

router = APIRouter(tags=["health"])


@router.get("/health", response_model=ApiResponse[dict[str, str]])
async def health() -> ApiResponse[dict[str, str]]:
    """进程存活探针。"""
    return ApiResponse(data={"status": "ok"})


@router.get("/ready", response_model=ApiResponse[dict[str, object]])
async def ready() -> JSONResponse | ApiResponse[dict[str, object]]:
    """依赖就绪探针（PostgreSQL + Redis）。"""
    pg_ok = await ping_postgres()
    redis_ok = await ping_redis()
    all_ready = pg_ok and redis_ok

    payload = ApiResponse(
        data={
            "status": "ready" if all_ready else "degraded",
            "dependencies": {
                "postgres": "up" if pg_ok else "down",
                "redis": "up" if redis_ok else "down",
            },
        }
    )
    if not all_ready:
        return JSONResponse(status_code=503, content=payload.model_dump())
    return payload
