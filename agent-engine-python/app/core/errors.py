from enum import IntEnum
from typing import Any

from pydantic import BaseModel, Field

from app.core.context import trace_id_var


class ErrorCode(IntEnum):
    """五位分段式错误码基线（1xxxx-6xxxx 互不串号）。"""

    OK = 0

    # 1xxxx：通用、协议与安全
    INVALID_PARAMS = 10001
    MISSING_TENANT_ID = 10002
    UNAUTHORIZED = 10401
    FORBIDDEN = 10403
    RATE_LIMITED = 10429

    # 2xxxx：知识库与 RAG
    UNSUPPORTED_DOC_FORMAT = 20001
    DOC_PARSE_FAILED = 20002
    EMBEDDING_FAILED = 20003
    KB_OR_DOC_NOT_FOUND = 20004

    # 3xxxx：大模型与推理层
    LLM_TIMEOUT = 30001
    LLM_RATE_LIMITED = 30002
    CONTEXT_LENGTH_EXCEEDED = 30003
    STRUCTURED_OUTPUT_FAILED = 30004
    GUARDRAIL_BLOCKED = 30005

    # 4xxxx：Agent 编排、Skill 与 HITL
    SKILL_NOT_FOUND = 40001
    MAX_STEPS_EXCEEDED = 40002
    INVALID_APPROVAL_STATE = 40003
    RUN_OR_SESSION_NOT_FOUND = 40004

    # 5xxxx：工具回调与外部协议（MCP / A2A）
    TOOL_CALLBACK_TIMEOUT = 50001
    TOOL_NOT_FOUND = 50002
    TOOL_EXECUTION_FAILED = 50003
    MCP_CALL_FAILED = 50004
    A2A_CALL_FAILED = 50005

    # 6xxxx：AI Infra 与执行沙箱
    SANDBOX_TIMEOUT = 60001
    SANDBOX_RESOURCE_EXCEEDED = 60002
    REDIS_STREAM_ERROR = 60003

    INTERNAL_ERROR = 10500


class ApiResponse[T](BaseModel):
    code: int = ErrorCode.OK
    message: str = "ok"
    data: T | None = None
    trace_id: str = Field(default_factory=lambda: trace_id_var.get())


class ErrorResponse(BaseModel):
    code: int
    message: str
    retryable: bool = False
    trace_id: str = Field(default_factory=lambda: trace_id_var.get())
    details: dict[str, Any] = Field(default_factory=dict)


class AppException(Exception):
    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        http_status: int = 400,
        retryable: bool = False,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.http_status = http_status
        self.retryable = retryable
        self.details = details or {}
