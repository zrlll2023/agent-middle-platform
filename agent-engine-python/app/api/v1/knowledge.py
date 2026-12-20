from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, File, Form, Query, UploadFile, status

from app.core.config import get_settings
from app.core.context import get_request_context
from app.core.errors import ApiResponse, AppException, ErrorCode
from app.rag import service
from app.rag.retriever import retrieve_knowledge
from app.rag.schemas import (
    DocumentResponse,
    KnowledgeBaseCreateRequest,
    KnowledgeBaseResponse,
    RetrieveRequest,
    RetrieveResponse,
)

router = APIRouter(prefix="/knowledge", tags=["knowledge"])

# 每次从上传流中读取 1MB，防止恶意或误传超大文件一次性把内存撑爆（OOM）
_UPLOAD_READ_CHUNK_BYTES = 1024 * 1024


async def _read_upload_bytes_with_limit(file: UploadFile, max_bytes: int) -> bytes:
    """分块读取上传文件内容并在超过体积上限时立刻熔断，防止大文件撑爆服务内存。"""
    chunks: list[bytes] = []
    total_size = 0

    while True:
        chunk = await file.read(_UPLOAD_READ_CHUNK_BYTES)
        if not chunk:
            break
        total_size += len(chunk)
        if total_size > max_bytes:
            max_mb = max_bytes // (1024 * 1024)
            raise AppException(
                ErrorCode.INVALID_PARAMS,
                f"上传文件体积超过上限（最大允许 {max_mb}MB）",
                http_status=413,
            )
        chunks.append(chunk)

    return b"".join(chunks)


@router.post("/bases", response_model=ApiResponse[KnowledgeBaseResponse])
async def create_knowledge_base(
    req: KnowledgeBaseCreateRequest,
) -> ApiResponse[KnowledgeBaseResponse]:
    """创建当前租户下的知识库。"""
    ctx = get_request_context()
    kb = await service.create_kb(ctx.tenant_id, req)
    return ApiResponse(data=kb)


@router.get("/bases", response_model=ApiResponse[list[KnowledgeBaseResponse]])
async def list_knowledge_bases() -> ApiResponse[list[KnowledgeBaseResponse]]:
    """查询当前租户下的知识库列表。"""
    ctx = get_request_context()
    items = await service.list_kbs(ctx.tenant_id)
    return ApiResponse(data=items)


@router.delete("/bases/{kb_id}", response_model=ApiResponse[dict[str, str]])
async def delete_knowledge_base(kb_id: str) -> ApiResponse[dict[str, str]]:
    """级联删除指定知识库及其下全部文档、切片与本地原始文件。"""
    ctx = get_request_context()
    await service.delete_kb(ctx.tenant_id, kb_id)
    return ApiResponse(data={"deleted_id": kb_id})


@router.post(
    "/documents",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=ApiResponse[DocumentResponse],
)
async def upload_document(
    background_tasks: BackgroundTasks,
    kb_id: Annotated[str, Form(..., description="目标知识库 ID 或 code")],
    file: Annotated[UploadFile, File(..., description="待上传的 pdf/docx/md/txt 文档")],
    title: Annotated[str | None, Form(description="可选展示标题，默认取文件名")] = None,
) -> ApiResponse[DocumentResponse]:
    """上传文档并异步触发后台解析与向量化入库（立即返回 202 与 pending 状态）。"""
    ctx = get_request_context()
    settings = get_settings()

    # 1. 按配置的体积上限分块读取上传文件，避免超大文件打爆内存
    max_bytes = max(1, settings.max_upload_file_size_mb) * 1024 * 1024
    file_bytes = await _read_upload_bytes_with_limit(file, max_bytes)
    filename = file.filename or "untitled.txt"

    # 2. 校验格式/文件头/去重，落盘并写入 pending 状态主记录
    doc, task_payload = await service.create_pending_document(
        tenant_id=ctx.tenant_id,
        kb_id_or_code=kb_id,
        filename=filename,
        file_bytes=file_bytes,
        title=title,
    )

    # 3. 把耗时的解析、父子切片与向量化交给 FastAPI BackgroundTasks 在响应发出后异步执行
    background_tasks.add_task(service.process_document_in_background, **task_payload)
    return ApiResponse(data=doc)


@router.get("/documents", response_model=ApiResponse[list[DocumentResponse]])
async def list_documents(
    kb_id: str | None = Query(default=None, description="可选，按知识库 ID 或 code 过滤"),
) -> ApiResponse[list[DocumentResponse]]:
    """查询当前租户下的文档列表与解析状态。"""
    ctx = get_request_context()
    items = await service.list_docs(ctx.tenant_id, kb_id)
    return ApiResponse(data=items)


@router.get("/documents/{doc_id}", response_model=ApiResponse[DocumentResponse])
async def get_document(doc_id: str) -> ApiResponse[DocumentResponse]:
    """按 doc_id 查询单篇文档详情及异步解析进度（pending / parsing / ready / failed）。"""
    ctx = get_request_context()
    doc = await service.get_doc(ctx.tenant_id, doc_id)
    return ApiResponse(data=doc)


@router.delete("/documents/{doc_id}", response_model=ApiResponse[dict[str, str]])
async def delete_document(doc_id: str) -> ApiResponse[dict[str, str]]:
    """删除指定文档及其关联父子切片与本地文件。"""
    ctx = get_request_context()
    await service.delete_doc(ctx.tenant_id, doc_id)
    return ApiResponse(data={"deleted_id": doc_id})


@router.post("/retrieve", response_model=ApiResponse[RetrieveResponse])
async def retrieve_documents(req: RetrieveRequest) -> ApiResponse[RetrieveResponse]:
    """混合检索调试接口，返回融合排序后的父切片及低分拒答判定。"""
    ctx = get_request_context()
    result = await retrieve_knowledge(
        tenant_id=ctx.tenant_id,
        query=req.query,
        knowledge_base_ids=req.knowledge_base_ids or None,
        top_k=req.top_k,
    )
    return ApiResponse(data=result)
