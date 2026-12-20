import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from opentelemetry import trace

from app.api.health import router as health_router
from app.api.v1 import v1_router
from app.core.config import get_settings
from app.core.context import (
    run_id_var,
    session_id_var,
    tenant_id_var,
    trace_id_var,
    user_id_var,
)
from app.core.database import close_db_pool, init_db_pool
from app.core.errors import AppException, ErrorCode, ErrorResponse
from app.core.logging import setup_logging
from app.core.redis_client import close_redis, init_redis
from app.core.telemetry import setup_telemetry


def _extract_trace_id(request: Request) -> str:
    span_ctx = trace.get_current_span().get_span_context()
    if span_ctx and span_ctx.is_valid:
        return f"{span_ctx.trace_id:032x}"
    traceparent = request.headers.get("traceparent", "")
    parts = traceparent.split("-")
    if len(parts) >= 2 and len(parts[1]) == 32:
        return parts[1]
    return uuid.uuid4().hex


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    setup_logging(settings.log_level)
    await init_db_pool(settings)
    await init_redis(settings)
    try:
        yield
    finally:
        await close_redis()
        await close_db_pool()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="agent-engine-python",
        version="0.1.0",
        lifespan=lifespan,
    )

    setup_telemetry(app, settings)

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        tenant_id = request.headers.get("X-Tenant-Id") or settings.default_tenant_id
        user_id = request.headers.get("X-User-Id", "")
        session_id = request.headers.get("X-Session-Id", "")
        trace_id = _extract_trace_id(request)

        t_token = tenant_id_var.set(tenant_id)
        u_token = user_id_var.set(user_id)
        s_token = session_id_var.set(session_id)
        tr_token = trace_id_var.set(trace_id)
        r_token = run_id_var.set("")
        try:
            response = await call_next(request)
            response.headers["X-Trace-Id"] = trace_id
            return response
        finally:
            tenant_id_var.reset(t_token)
            user_id_var.reset(u_token)
            session_id_var.reset(s_token)
            trace_id_var.reset(tr_token)
            run_id_var.reset(r_token)

    @app.exception_handler(AppException)
    async def app_exception_handler(_request: Request, exc: AppException) -> JSONResponse:
        body = ErrorResponse(
            code=int(exc.code),
            message=exc.message,
            retryable=exc.retryable,
            details=exc.details,
        )
        return JSONResponse(status_code=exc.http_status, content=body.model_dump())

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        body = ErrorResponse(
            code=int(ErrorCode.INVALID_PARAMS),
            message="请求参数校验失败",
            retryable=False,
            details={"errors": exc.errors()},
        )
        return JSONResponse(status_code=400, content=body.model_dump())

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, _exc: Exception) -> JSONResponse:
        body = ErrorResponse(
            code=int(ErrorCode.INTERNAL_ERROR),
            message="引擎内部异常",
            retryable=False,
        )
        return JSONResponse(status_code=500, content=body.model_dump())

    app.include_router(health_router)
    app.include_router(v1_router)
    return app


app = create_app()
