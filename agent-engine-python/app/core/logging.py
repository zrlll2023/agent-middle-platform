import logging
import sys

from app.core.context import run_id_var, tenant_id_var, trace_id_var


class ContextFilter(logging.Filter):
    """自动向每条日志注入 trace_id、tenant_id、run_id 三个上下文维度。"""

    def filter(self, record: logging.LogRecord) -> bool:
        record.trace_id = trace_id_var.get() or "-"
        record.tenant_id = tenant_id_var.get() or "-"
        record.run_id = run_id_var.get() or "-"
        return True


def setup_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.addFilter(ContextFilter())
    handler.setFormatter(
        logging.Formatter(
            fmt=(
                "%(asctime)s %(levelname)s [trace=%(trace_id)s tenant=%(tenant_id)s "
                "run=%(run_id)s] %(name)s - %(message)s"
            ),
            datefmt="%Y-%m-%dT%H:%M:%S",
        )
    )

    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(level.upper())
    root.addHandler(handler)
