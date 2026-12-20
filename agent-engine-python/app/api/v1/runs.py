import json
import logging
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter
from sse_starlette.sse import EventSourceResponse

from app.core.context import get_request_context
from app.core.errors import ApiResponse, AppException, ErrorCode, ErrorResponse
from app.core.ids import new_id
from app.rag import service
from app.rag.schemas import RunRequest, RunResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/runs", tags=["runs"])


def _format_sse_frame(event_name: str, payload: dict[str, Any]) -> dict[str, str]:
    """构造符合契约规范的结构化 SSE 事件帧（含 evt_ 前缀 ID）。"""
    return {
        "id": new_id("evt"),
        "event": event_name,
        "data": json.dumps(payload, ensure_ascii=False),
    }


@router.post("", response_model=None)
async def create_run(req: RunRequest) -> ApiResponse[RunResponse] | EventSourceResponse:
    """发起知识库溯源问答，根据 stream 参数返回同步 JSON 或结构化 SSE 事件流。

    流式模式下自动捕获业务异常与未知异常，通过同构 error + done(failed) 事件通知调用方。
    """
    ctx = get_request_context()

    # 1. 非流式模式：直接同步执行检索与生成，返回统一 ApiResponse 包装
    if not req.stream:
        result = await service.answer_query(ctx.tenant_id, req)
        return ApiResponse(data=result)

    # 2. 流式模式：组装 SSE 异步事件生成器，按契约推送 citation / delta / done / error
    async def _event_generator() -> AsyncIterator[dict[str, str]]:
        """消费问答事件流，发生异常时输出同构 error 帧与 failed 结束帧。"""
        try:
            async for event_name, payload in service.stream_answer_events(ctx.tenant_id, req):
                yield _format_sse_frame(event_name, payload)
        except AppException as exc:
            err = ErrorResponse(
                code=int(exc.code),
                message=exc.message,
                retryable=exc.retryable,
                trace_id=ctx.trace_id,
                details=exc.details,
            )
            yield _format_sse_frame("error", err.model_dump())
            yield _format_sse_frame("done", {"status": "failed"})
        except Exception:
            logger.exception("Unhandled error during SSE run stream")
            err = ErrorResponse(
                code=int(ErrorCode.INTERNAL_ERROR),
                message="流式问答执行异常",
                retryable=False,
                trace_id=ctx.trace_id,
            )
            yield _format_sse_frame("error", err.model_dump())
            yield _format_sse_frame("done", {"status": "failed"})

    return EventSourceResponse(_event_generator())
