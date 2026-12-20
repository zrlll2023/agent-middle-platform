from app.rag.retriever import extract_exact_terms, fuse_with_rrf, is_low_relevance
from app.rag.schemas import RetrievedChunk
from app.rag.service import build_citations, build_rag_messages


def test_fuse_with_rrf_merges_parent_and_boosts_dual_hit() -> None:
    """验证双路命中父块获得更高 RRF 分数且同 parent_id 正确去重归并。"""
    vector_hits = [
        {"id": "c1", "parent_id": "p1", "cosine_score": 0.82},
        {"id": "c2", "parent_id": "p2", "cosine_score": 0.78},
        {"id": "c3", "parent_id": "p2", "cosine_score": 0.75},
    ]
    fts_hits = [
        {"id": "c4", "parent_id": "p2", "fts_score": 0.90},
        {"id": "c5", "parent_id": "p3", "fts_score": 0.50},
    ]

    fused = fuse_with_rrf(vector_hits, fts_hits, rrf_k=60, top_k=3)
    assert [item.parent_id for item in fused] == ["p2", "p1", "p3"]
    assert fused[0].cosine_score == 0.78
    assert fused[0].fts_score == 0.90


def test_extract_exact_terms_and_trgm_rrf_fusion() -> None:
    """验证能从提问中提取局部报错码/型号，并将 pg_trgm 兜底命中并入 RRF 融合。"""
    terms = extract_exact_terms("请问报错 40128 和 ERR_PAY_40128 怎么排查？", min_length=3)
    assert terms == ["40128", "ERR_PAY_40128"]

    # 纯中文自然语言提问不应误提取精确码，避免无谓的 pg_trgm 查询
    assert extract_exact_terms("公司年假怎么请？", min_length=3) == []

    # 验证只有 pg_trgm 命中时也能进入融合结果且记录 trgm_score
    fused = fuse_with_rrf(
        vector_hits=[{"id": "c1", "parent_id": "p1", "cosine_score": 0.21}],
        fts_hits=[],
        trgm_hits=[{"id": "c2", "parent_id": "p9", "trgm_score": 0.45}],
        rrf_k=60,
        top_k=2,
    )
    parent_ids = [item.parent_id for item in fused]
    assert "p9" in parent_ids
    trgm_entry = next(item for item in fused if item.parent_id == "p9")
    assert trgm_entry.trgm_score == 0.45


def test_is_low_relevance_rules() -> None:
    """验证空结果与低向量分无关键词/子串命中触发拒答，任一路命中则不误杀。"""
    assert is_low_relevance([], 0.35) is True

    low_chunk = RetrievedChunk(
        parent_id="p1",
        doc_id="d1",
        kb_id="kb1",
        title="政策",
        content="内容",
        cosine_score=0.20,
        fts_score=0.0,
        trgm_score=0.0,
        rrf_score=0.016,
    )
    assert is_low_relevance([low_chunk], 0.35) is True

    fts_hit_chunk = low_chunk.model_copy(update={"fts_score": 0.12})
    assert is_low_relevance([fts_hit_chunk], 0.35) is False

    trgm_hit_chunk = low_chunk.model_copy(update={"trgm_score": 0.35})
    assert is_low_relevance([trgm_hit_chunk], 0.35) is False

    high_vec_chunk = low_chunk.model_copy(update={"cosine_score": 0.62})
    assert is_low_relevance([high_vec_chunk], 0.35) is False


def test_build_citations_and_messages_format() -> None:
    """验证引用编号、页码与 RAG Prompt 拼装格式符合契约。"""
    chunk = RetrievedChunk(
        parent_id="p1",
        doc_id="doc_01",
        kb_id="kb_01",
        title="售后制度.pdf",
        page_start=3,
        page_end=3,
        content="签收7天内支持无理由退货。",
        cosine_score=0.88,
        fts_score=0.5,
        rrf_score=0.03,
    )
    citations = build_citations([chunk])
    assert len(citations) == 1
    assert citations[0].index == 1
    assert citations[0].page == 3

    messages = build_rag_messages("几天内能退货？", [chunk])
    assert len(messages) == 2
    assert "[1] 文档：售后制度.pdf（第3页）" in messages[1]["content"]
