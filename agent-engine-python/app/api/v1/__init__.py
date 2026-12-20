from fastapi import APIRouter

from app.api.v1.knowledge import router as knowledge_router
from app.api.v1.runs import router as runs_router

v1_router = APIRouter(prefix="/api/v1")
v1_router.include_router(knowledge_router)
v1_router.include_router(runs_router)
