import asyncio
import re
from dataclasses import dataclass
from typing import Any

from app.core.config import get_settings
from app.llm.client import embed_texts
from app.rag import repository
from app.rag.chunker import segment_for_fts
from app.rag.schemas import RetrievedChunk, RetrieveResponse

# 匹配包含字母、数字、连字符或下划线的编号/型号/报错码片段（例如 40128、ERR_PAY_40128、ORD-2026）
_EXACT_CODE_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{1,}")


@dataclass
class FusedParentScore:
    """RRF 融合排序过程中，每个父切片（parent_id）对应的综合得分记录。"""

    parent_id: str
    rrf_score: float = 0.0
    cosine_score: float = 0.0
    fts_score: float = 0.0
    trgm_score: float = 0.0


def extract_exact_terms(query: str, *, min_length: int = 3) -> list[str]:
    """从用户提问中提取疑似编号/型号/报错码的精确词元，供 pg_trgm 子串兜底使用。

    过滤规则：
    - 长度必须 >= min_length（默认 3，避免把 1~2 位的单个字母或数字拿去做模糊扫表）；
    - 必须包含至少一个数字或连接符（- / _），或是纯英文字母且长度 >= 4，避免误匹配普通短英文词；
    - 最多返回 5 个去重后的词元，控制数据库查询开销。
    """
    candidates = _EXACT_CODE_PATTERN.findall(query)
    terms: list[str] = []
    seen: set[str] = set()

    for raw in candidates:
        cleaned = raw.strip("-_")
        if len(cleaned) < min_length:
            continue

        has_digit_or_sep = False
        for ch in cleaned:
            if ch.isdigit() or ch in ("-", "_"):
                has_digit_or_sep = True
                break

        # 纯英文单词如果太短（如 "api"）容易误召回，要求长度 >= 4；带数字或连接符则放宽到 min_length
        if not has_digit_or_sep and len(cleaned) < 4:
            continue

        lower_key = cleaned.lower()
        if lower_key in seen:
            continue
        seen.add(lower_key)
        terms.append(cleaned)
        if len(terms) >= 5:
            break

    return terms


def fuse_with_rrf(
    vector_hits: list[dict[str, Any]],
    fts_hits: list[dict[str, Any]],
    trgm_hits: list[dict[str, Any]] | None = None,
    *,
    rrf_k: int = 60,
    top_k: int = 5,
) -> list[FusedParentScore]:
    """把“向量召回”、“关键词全文召回”与“局部精确词兜底”多路结果用 RRF 公式合并打分并去重排序。

    原理说明：
    - RRF（倒数排名融合）公式：单次命中得分 = 1 / (rrf_k + 排名)，排名越靠前得分越高；
    - 同一个父切片如果被多路同时命中，或下属多个子切片都被命中，得分会自动累加并排到最前面；
    - 同时保留该父切片最高的 cosine_score / fts_score / trgm_score，供后续低相关拒答判定使用。
    """
    # 用字典按 parent_id 归并得分，相当于 Java 的 Map<String, FusedParentScore>
    merged: dict[str, FusedParentScore] = {}

    # 1. 处理向量召回路径（排名从 1 开始）
    for rank, row in enumerate(vector_hits, start=1):
        pid = str(row["parent_id"])
        if pid not in merged:
            merged[pid] = FusedParentScore(parent_id=pid)

        entry = merged[pid]
        entry.rrf_score += 1.0 / (rrf_k + rank)

        score = float(row.get("cosine_score", 0.0))
        if score > entry.cosine_score:
            entry.cosine_score = score

    # 2. 处理关键词全文召回路径（排名从 1 开始）
    for rank, row in enumerate(fts_hits, start=1):
        pid = str(row["parent_id"])
        if pid not in merged:
            merged[pid] = FusedParentScore(parent_id=pid)

        entry = merged[pid]
        entry.rrf_score += 1.0 / (rrf_k + rank)

        score = float(row.get("fts_score", 0.0))
        if score > entry.fts_score:
            entry.fts_score = score

    # 3. 处理 pg_trgm 局部精确词子串兜底路径（如有命中则并入 RRF）
    if trgm_hits:
        for rank, row in enumerate(trgm_hits, start=1):
            pid = str(row["parent_id"])
            if pid not in merged:
                merged[pid] = FusedParentScore(parent_id=pid)

            entry = merged[pid]
            entry.rrf_score += 1.0 / (rrf_k + rank)

            score = float(row.get("trgm_score", 0.0))
            if score > entry.trgm_score:
                entry.trgm_score = score

    # 4. 按综合分从高到低排序（reverse=True 表示降序），截取前 top_k 条
    all_entries = list(merged.values())
    all_entries.sort(
        key=lambda item: (item.rrf_score, item.cosine_score, item.fts_score, item.trgm_score),
        reverse=True,
    )
    return all_entries[:top_k]


def is_low_relevance(items: list[RetrievedChunk], min_cosine_score: float) -> bool:
    """判断检索结果是否整体不相关，用于决定是否触发“可靠拒答”防止大模型瞎编。

    判定规则：
    - 一条都没搜到 -> 返回 True（拒答）；
    - 最高向量相似度低于阈值，且全文路和 pg_trgm 精确子串路都没命中 -> 返回 True（拒答）；
    - 只要向量足够相关，或者命中了关键词/局部编号 -> 返回 False（放行回答）。
    """
    if not items:
        return True

    max_cosine = 0.0
    has_keyword_hit = False
    for item in items:
        if item.cosine_score > max_cosine:
            max_cosine = item.cosine_score
        if item.fts_score > 0.0 or item.trgm_score > 0.0:
            has_keyword_hit = True

    return max_cosine < min_cosine_score and not has_keyword_hit


async def retrieve_knowledge(
    *,
    tenant_id: str,
    query: str,
    knowledge_base_ids: list[str] | None = None,
    top_k: int | None = None,
) -> RetrieveResponse:
    """独立的标准混合检索入口函数（不依赖 HTTP 对象，方便 Step 1.2 直接挂给 Agent 调用）。

    执行流程：
    1. 如果指定了知识库范围，先解析成当前租户下真实存在的 kb_id 列表；
    2. 并行把用户问题转成向量 + 做中文分词，并提取疑似局部编号/报错码词元；
    3. 并行去 PostgreSQL 查“向量最相似的子块”、“全文关键词匹配的子块”
       与（按需触发的）“pg_trgm 子串兜底子块”；
    4. 在内存中用 RRF 融合排序，再回表查出完整父段落和文档标题；
    5. 判断相关性是否达标，组装标准检索结果返回。
    """
    settings = get_settings()
    final_top_k = top_k if top_k is not None else settings.rag_default_top_k

    # 1. 解析限定的知识库 ID / code；如果传了范围但一个都没找到，直接返回空结果
    resolved_kb_ids: list[str] | None = None
    if knowledge_base_ids:
        resolved_kb_ids = await repository.resolve_kb_ids(tenant_id, knowledge_base_ids)
        if not resolved_kb_ids:
            return RetrieveResponse(query=query, low_relevance=True, items=[])

    # 2. 并行执行两件事：调接口算问题向量 + 在线程池做中文分词（类似 Java CompletableFuture.allOf）
    vectors, segmented_query = await asyncio.gather(
        embed_texts([query]),
        asyncio.to_thread(segment_for_fts, query),
    )
    query_embedding = vectors[0]

    # 按配置提取局部编号/报错码词元；普通纯中文自然语言问题不会触发 pg_trgm 查询，零额外开销
    exact_terms: list[str] = []
    if settings.rag_trgm_enabled:
        exact_terms = extract_exact_terms(query, min_length=settings.rag_trgm_min_token_length)

    # 3. 并行执行单库多路检索（向量路 + 全文关键词路 + 可选 pg_trgm 子串兜底路）
    vector_task = repository.search_vector_chunks(
        tenant_id=tenant_id,
        query_embedding=query_embedding,
        kb_ids=resolved_kb_ids,
        limit=settings.rag_recall_limit,
    )
    fts_task = repository.search_fts_chunks(
        tenant_id=tenant_id,
        segmented_query=segmented_query,
        kb_ids=resolved_kb_ids,
        limit=settings.rag_recall_limit,
    )

    if exact_terms:
        trgm_task = repository.search_trgm_chunks(
            tenant_id=tenant_id,
            exact_terms=exact_terms,
            kb_ids=resolved_kb_ids,
            limit=settings.rag_recall_limit,
        )
        vector_hits, fts_hits, trgm_hits = await asyncio.gather(
            vector_task, fts_task, trgm_task
        )
    else:
        vector_hits, fts_hits = await asyncio.gather(vector_task, fts_task)
        trgm_hits = []

    # 4. 对多路结果做 RRF 融合排序，拿到排名前 Top-K 的父切片 ID
    fused_scores = fuse_with_rrf(
        vector_hits,
        fts_hits,
        trgm_hits,
        rrf_k=settings.rag_rrf_k,
        top_k=final_top_k,
    )

    parent_ids: list[str] = []
    for score in fused_scores:
        parent_ids.append(score.parent_id)

    # 5. 根据父切片 ID 批量回表查询完整父段落内容与文档标题，按融合顺序组装返回
    parent_map = await repository.get_parent_chunks_by_ids(tenant_id, parent_ids)
    items: list[RetrievedChunk] = []
    for score in fused_scores:
        parent = parent_map.get(score.parent_id)
        if parent is None:
            continue
        items.append(
            RetrievedChunk(
                parent_id=score.parent_id,
                doc_id=str(parent["doc_id"]),
                kb_id=str(parent["kb_id"]),
                title=str(parent["title"]),
                page_start=parent.get("page_start"),
                page_end=parent.get("page_end"),
                content=str(parent["content"]),
                cosine_score=round(score.cosine_score, 4),
                fts_score=round(score.fts_score, 4),
                trgm_score=round(score.trgm_score, 4),
                rrf_score=round(score.rrf_score, 6),
            )
        )

    # 6. 评估是否低相关（供问答接口决定是否触发拒答）
    low_rel = is_low_relevance(items, settings.rag_min_cosine_score)
    return RetrieveResponse(query=query, low_relevance=low_rel, items=items)
