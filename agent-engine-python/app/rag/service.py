import asyncio
import logging
import shutil
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from psycopg.errors import UniqueViolation

from app.core.config import get_settings
from app.core.errors import AppException, ErrorCode
from app.core.ids import new_id
from app.llm.client import chat_completion, embed_texts, stream_chat_completion
from app.rag import repository
from app.rag.chunker import build_parent_child_chunks
from app.rag.parser import (
    compute_sha256,
    detect_file_type,
    parse_document_pages,
    validate_file_content,
)
from app.rag.retriever import retrieve_knowledge
from app.rag.schemas import (
    CitationSource,
    DocumentResponse,
    KnowledgeBaseCreateRequest,
    KnowledgeBaseResponse,
    RetrievedChunk,
    RunRequest,
    RunResponse,
)

logger = logging.getLogger(__name__)

# 当知识库中查不到相关资料时，直接返回这段固定拒答文案，避免大模型胡编乱造
REFUSAL_MESSAGE = "抱歉，我在当前知识库中未检索到与您问题充分相关的依据，无法给出可靠回答。"

# 约束大模型的系统提示词：强制只看参考资料回答，并在句尾标出 [1]、[2] 来源编号
_RAG_SYSTEM_PROMPT = (
    "你是一个严谨的企业知识库问答助手。请严格仅依据下方【参考资料】回答用户问题。\n"
    "规则：\n"
    "1. 在引用某条资料的事实或条款后，必须使用对应编号标注出处，例如 [1]、[2]。\n"
    "2. 严禁编造参考资料中未提及的数字、型号、政策或结论。\n"
    "3. 如果参考资料不足以回答该问题，请直接明确说明“当前知识库中未找到相关依据”。"
)


async def create_kb(
    tenant_id: str, req: KnowledgeBaseCreateRequest
) -> KnowledgeBaseResponse:
    """在当前租户下创建一个知识库，并强制校验向量维度与系统配置一致。

    如果同一个租户下已经有相同 code 的知识库，会捕获数据库唯一约束错误并返回 409 提示。
    """
    # 1. 决定本次建库使用的向量模型与维度（请求没传时就用 .env 里的默认值）
    settings = get_settings()
    embedding_model = req.embedding_model or settings.embedding_model
    embedding_dim = req.embedding_dim or settings.embedding_dim

    if embedding_dim != settings.embedding_dim:
        msg = (
            f"embedding_dim({embedding_dim}) 必须与系统配置 "
            f"EMBEDDING_DIM({settings.embedding_dim}) 一致"
        )
        raise AppException(ErrorCode.INVALID_PARAMS, msg, http_status=400)

    # 2. 写入数据库；如果 code 重复则转成友好的业务异常
    try:
        row = await repository.create_knowledge_base(
            tenant_id=tenant_id,
            code=req.code,
            name=req.name,
            description=req.description,
            embedding_model=embedding_model,
            embedding_dim=embedding_dim,
            chunk_config=req.chunk_config,
        )
    except UniqueViolation as exc:
        raise AppException(
            ErrorCode.INVALID_PARAMS,
            f"知识库 code '{req.code}' 在当前租户下已存在",
            http_status=409,
        ) from exc

    return KnowledgeBaseResponse.model_validate(row)


async def list_kbs(tenant_id: str) -> list[KnowledgeBaseResponse]:
    """查询当前租户下的全部知识库，并转换成标准响应对象列表。"""
    rows = await repository.list_knowledge_bases(tenant_id)
    result: list[KnowledgeBaseResponse] = []
    for row in rows:
        result.append(KnowledgeBaseResponse.model_validate(row))
    return result


async def delete_kb(tenant_id: str, kb_id: str) -> None:
    """级联删除指定知识库（连同文档和切片），并清理本地磁盘中对应的上传文件目录。"""
    # 1. 从数据库级联删除知识库记录
    deleted = await repository.delete_knowledge_base(tenant_id, kb_id)
    if not deleted:
        raise AppException(
            ErrorCode.KB_OR_DOC_NOT_FOUND,
            f"知识库不存在：{kb_id}",
            http_status=404,
        )

    # 2. 清理该知识库在本地磁盘上的原始文件目录，避免长期留下孤儿文件占满磁盘
    settings = get_settings()
    kb_dir = Path(settings.storage_local_dir) / tenant_id / kb_id
    if kb_dir.exists():
        try:
            shutil.rmtree(kb_dir)
        except OSError:
            logger.warning("Failed to remove local knowledge base directory: %s", kb_dir)


async def create_pending_document(
    *,
    tenant_id: str,
    kb_id_or_code: str,
    filename: str,
    file_bytes: bytes,
    title: str | None = None,
) -> tuple[DocumentResponse, dict[str, Any]]:
    """接收上传文件，完成前置校验、落盘并插入 pending 状态记录，立刻返回给调用方。

    返回值：
        (doc_resp, task_payload)：前者立刻作为 202 响应返回前端，后者交给后台任务继续解析入库。
    """
    settings = get_settings()

    # 1. 校验知识库是否存在、后缀名是否支持、以及文件真实头部内容是否合法
    kb = await repository.get_knowledge_base(tenant_id, kb_id_or_code)
    if kb is None:
        raise AppException(
            ErrorCode.KB_OR_DOC_NOT_FOUND,
            f"知识库不存在：{kb_id_or_code}",
            http_status=404,
        )

    file_type = detect_file_type(filename)
    validate_file_content(file_bytes, file_type)

    # 2. 计算 SHA-256 去重校验，防止同一知识库重复上传相同文件
    file_hash = compute_sha256(file_bytes)
    existing = await repository.find_active_document_by_hash(tenant_id, kb["id"], file_hash)
    if existing is not None:
        raise AppException(
            ErrorCode.INVALID_PARAMS,
            f"该文档已在知识库中存在（doc_id={existing['id']}），请勿重复上传",
            http_status=409,
        )

    # 3. 落盘本地文件并插入 pending 主记录；若遇并发重复上传冲突则清理临时文件并返 409
    storage_path = _save_upload_file(
        settings.storage_local_dir, tenant_id, kb["id"], filename, file_bytes
    )
    doc_title = (title or Path(filename).stem).strip() or filename
    try:
        doc_row = await repository.create_document(
            tenant_id=tenant_id,
            kb_id=kb["id"],
            title=doc_title,
            file_name=filename,
            file_type=file_type,
            file_size=len(file_bytes),
            file_hash=file_hash,
            storage_uri=str(storage_path),
            status="pending",
        )
    except UniqueViolation as exc:
        _safe_unlink(storage_path)
        raise AppException(
            ErrorCode.INVALID_PARAMS,
            "检测到并发重复上传同一文档，请勿重复提交",
            http_status=409,
        ) from exc

    doc_resp = DocumentResponse.model_validate(doc_row)
    task_payload = {
        "tenant_id": tenant_id,
        "kb_id": str(kb["id"]),
        "doc_id": doc_resp.id,
        "file_type": file_type,
        "storage_path": storage_path,
        "embedding_model": str(kb["embedding_model"]),
        "chunk_config": kb.get("chunk_config") or {},
    }
    return doc_resp, task_payload


async def process_document_in_background(
    *,
    tenant_id: str,
    kb_id: str,
    doc_id: str,
    file_type: str,
    storage_path: Path,
    embedding_model: str,
    chunk_config: dict[str, Any],
) -> None:
    """后台异步任务：推进文档状态 pending -> parsing -> ready / failed。

    由 FastAPI BackgroundTasks 在返回 202 响应后异步调度执行；
    内部捕获所有异常并回写 failed 状态与错误原因，避免后台异常静默丢失。
    """
    settings = get_settings()
    try:
        # 1. 将文档状态从 pending 切换为 parsing
        await repository.mark_document_parsing(tenant_id, doc_id)

        # 2. 在后台线程池中解析文档，避免阻塞主事件循环
        pages = await asyncio.to_thread(parse_document_pages, storage_path, file_type)
        if not pages:
            raise AppException(
                ErrorCode.DOC_PARSE_FAILED,
                "文档中未提取到有效文本内容",
                http_status=400,
            )

        # 3. 读取切片配置并在线程池中执行父子切片
        parent_size = int(chunk_config.get("parent_size", settings.rag_parent_chunk_size))
        parent_overlap = int(chunk_config.get("parent_overlap", settings.rag_parent_chunk_overlap))
        child_size = int(chunk_config.get("child_size", settings.rag_child_chunk_size))
        child_overlap = int(chunk_config.get("child_overlap", settings.rag_child_chunk_overlap))

        parents = await asyncio.to_thread(
            build_parent_child_chunks,
            pages,
            parent_size=parent_size,
            parent_overlap=parent_overlap,
            child_size=child_size,
            child_overlap=child_overlap,
        )

        # 收集所有子切片文本用于批量计算向量
        child_texts: list[str] = []
        for parent in parents:
            for child in parent.children:
                child_texts.append(child.content)

        if not child_texts:
            raise AppException(
                ErrorCode.DOC_PARSE_FAILED,
                "文档切分后无有效切片",
                http_status=400,
            )

        # 4. 批量调用 Embedding 接口（内含单批指数退避重试）
        embeddings = await embed_texts(child_texts, model=embedding_model)

        # 5. 计算最大页码，并在单事务内原子写入父子切片、把文档状态改为 ready
        max_page = 1
        for page in pages:
            if page.page_no > max_page:
                max_page = page.page_no

        await repository.save_chunks_and_mark_ready(
            tenant_id=tenant_id,
            kb_id=kb_id,
            doc_id=doc_id,
            page_count=max_page,
            parents=parents,
            child_embeddings=embeddings,
        )
        logger.info("Document ingested successfully in background: doc_id=%s", doc_id)
    except Exception as exc:
        logger.exception("Background document ingestion failed: doc_id=%s", doc_id)
        try:
            await repository.mark_document_failed(tenant_id, doc_id, str(exc))
        except Exception:
            logger.exception("Failed to mark document as failed: doc_id=%s", doc_id)


def _safe_unlink(path: Path) -> None:
    """安全删除单个本地文件，文件不存在或无权限时仅记录告警不抛出异常。"""
    if path.exists():
        try:
            path.unlink()
        except OSError:
            logger.warning("Failed to remove local file: %s", path)


def _save_upload_file(
    base_dir: str, tenant_id: str, kb_id: str, filename: str, data: bytes
) -> Path:
    """把上传的文件字节保存到本地目录（按 租户/知识库 分目录，文件名加唯一前缀防止覆盖）。"""
    target_dir = Path(base_dir) / tenant_id / kb_id
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"{new_id('file')}_{Path(filename).name}"
    target_path = target_dir / safe_name
    target_path.write_bytes(data)
    return target_path


async def list_docs(tenant_id: str, kb_id_or_code: str | None = None) -> list[DocumentResponse]:
    """查询当前租户的文档列表；如果传了 kb_id_or_code 则只查该知识库下的文档。"""
    target_kb_id: str | None = None
    if kb_id_or_code:
        kb = await repository.get_knowledge_base(tenant_id, kb_id_or_code)
        if kb is None:
            return []
        target_kb_id = str(kb["id"])

    rows = await repository.list_documents(tenant_id, target_kb_id)
    result: list[DocumentResponse] = []
    for row in rows:
        result.append(DocumentResponse.model_validate(row))
    return result


async def get_doc(tenant_id: str, doc_id: str) -> DocumentResponse:
    """按 doc_id 查询单篇文档详情与当前解析状态（pending / parsing / ready / failed）。"""
    row = await repository.get_document(tenant_id, doc_id)
    if row is None:
        raise AppException(
            ErrorCode.KB_OR_DOC_NOT_FOUND,
            f"文档不存在：{doc_id}",
            http_status=404,
        )
    return DocumentResponse.model_validate(row)


async def delete_doc(tenant_id: str, doc_id: str) -> None:
    """级联删除文档及其父子切片，并顺手清理本地保存的原始文件。"""
    # 1. 从数据库删除文档记录（关联的父子切片会自动级联删除）
    deleted = await repository.delete_document(tenant_id, doc_id)
    if deleted is None:
        raise AppException(
            ErrorCode.KB_OR_DOC_NOT_FOUND,
            f"文档不存在：{doc_id}",
            http_status=404,
        )

    # 2. 尝试删除本地原文件（即使磁盘文件已被手动删掉也不影响接口返回成功）
    storage_uri = deleted.get("storage_uri")
    if storage_uri:
        _safe_unlink(Path(storage_uri))


def build_citations(chunks: list[RetrievedChunk]) -> list[CitationSource]:
    """把检索命中的父切片转成从 1 开始编号的溯源引用列表（含文档名、页码和摘要）。"""
    citations: list[CitationSource] = []
    for idx, chunk in enumerate(chunks, start=1):
        # 去掉换行并截取前 160 字作为前端展示用的引用摘要
        snippet = chunk.content.replace("\n", " ").strip()[:160]
        citations.append(
            CitationSource(
                index=idx,
                doc_id=chunk.doc_id,
                title=chunk.title,
                page=chunk.page_start,
                page_end=chunk.page_end,
                snippet=snippet,
            )
        )
    return citations


def build_rag_messages(query: str, chunks: list[RetrievedChunk]) -> list[dict[str, str]]:
    """把编号后的参考资料和用户问题拼成 OpenAI 标准的 messages 数组，准备发给大模型。"""
    context_blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        if chunk.page_start == chunk.page_end:
            page_label = f"第{chunk.page_start}页"
        else:
            page_label = f"第{chunk.page_start}-{chunk.page_end}页"
        block = f"[{idx}] 文档：{chunk.title}（{page_label}）\n{chunk.content}"
        context_blocks.append(block)

    joined_context = "\n\n".join(context_blocks)
    user_prompt = f"【参考资料】\n{joined_context}\n\n【用户问题】\n{query}"
    return [
        {"role": "system", "content": _RAG_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


async def answer_query(tenant_id: str, req: RunRequest) -> RunResponse:
    """非流式知识库问答：先检索 -> 低相关则直接拒答 -> 命中则调大模型生成带引用回答。"""
    run_id = new_id("run")

    # 1. 调用独立的混合检索函数查出最相关的父切片
    retrieval = await retrieve_knowledge(
        tenant_id=tenant_id,
        query=req.query,
        knowledge_base_ids=req.knowledge_base_ids,
        top_k=req.top_k,
    )

    # 2. 如果相关性过低，直接返回固定拒答文案，不调用大模型以杜绝幻觉
    if retrieval.low_relevance:
        return RunResponse(
            run_id=run_id,
            status="completed",
            answer=REFUSAL_MESSAGE,
            refused=True,
            citations=[],
        )

    # 3. 拼装带编号 [1][2] 的参考资料，调用大模型一次性生成答案
    citations = build_citations(retrieval.items)
    messages = build_rag_messages(req.query, retrieval.items)
    answer = await chat_completion(messages)
    return RunResponse(
        run_id=run_id,
        status="completed",
        answer=answer,
        refused=False,
        citations=citations,
    )


async def stream_answer_events(
    tenant_id: str, req: RunRequest
) -> AsyncIterator[tuple[str, dict[str, object]]]:
    """流式知识库问答：通过 yield 依次向 SSE 路由推送 citation、delta、done 事件。

    说明：每次 yield (事件名, 数据字典) 都会立刻发给前端，前端就能看到打字机效果。
    """
    run_id = new_id("run")

    # 1. 先执行混合检索
    retrieval = await retrieve_knowledge(
        tenant_id=tenant_id,
        query=req.query,
        knowledge_base_ids=req.knowledge_base_ids,
        top_k=req.top_k,
    )

    # 2. 低相关时直接推送：空引用列表 -> 拒答文案 -> 结束事件
    if retrieval.low_relevance:
        yield "citation", {"sources": []}
        yield "delta", {"content": REFUSAL_MESSAGE}
        yield "done", {"run_id": run_id, "status": "completed"}
        return

    # 3. 先把参考来源清单发给前端，前端在流式展示正文里的 [1] 时就能直接关联出处
    citations = build_citations(retrieval.items)
    source_dicts: list[dict[str, object]] = []
    for item in citations:
        source_dicts.append(item.model_dump())
    yield "citation", {"sources": source_dicts}

    # 4. 逐块消费大模型的流式输出并推送 delta，最后发 done 事件收尾
    messages = build_rag_messages(req.query, retrieval.items)
    async for delta in stream_chat_completion(messages):
        yield "delta", {"content": delta}

    yield "done", {"run_id": run_id, "status": "completed"}
