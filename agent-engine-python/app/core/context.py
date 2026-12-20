from contextvars import ContextVar
from dataclasses import dataclass

tenant_id_var: ContextVar[str] = ContextVar("tenant_id", default="")
user_id_var: ContextVar[str] = ContextVar("user_id", default="")
session_id_var: ContextVar[str] = ContextVar("session_id", default="")
trace_id_var: ContextVar[str] = ContextVar("trace_id", default="")
run_id_var: ContextVar[str] = ContextVar("run_id", default="")


@dataclass(frozen=True)
class RequestContext:
    tenant_id: str
    user_id: str = ""
    session_id: str = ""
    trace_id: str = ""


def get_request_context() -> RequestContext:
    return RequestContext(
        tenant_id=tenant_id_var.get(),
        user_id=user_id_var.get(),
        session_id=session_id_var.get(),
        trace_id=trace_id_var.get(),
    )
