import asyncio
import sys

import uvicorn

from app.core.config import get_settings

if __name__ == "__main__":
    # psycopg3 异步模式在 Windows 下需要 SelectorEventLoop
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=settings.app_env == "dev",
        loop="asyncio",
    )
