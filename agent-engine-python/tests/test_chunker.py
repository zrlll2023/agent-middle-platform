from app.rag.chunker import build_parent_child_chunks, segment_for_fts
from app.rag.parser import PageContent


def test_segment_for_fts_preserves_chinese_and_codes() -> None:
    """验证中文分词同时保留精确订单号、型号与报错码。"""
    segmented = segment_for_fts("订单 ORD-20261219 出现报错码 ERR_504，售后支持7天无理由退货。")
    tokens = set(segmented.split())
    assert "ord-20261219" in tokens
    assert "err_504" in tokens
    assert "退货" in tokens


def test_build_parent_child_chunks_tracks_page_range() -> None:
    """验证多页文档父子切片生成准确且保留起始与结束页码。"""
    page2_text = "第二页条款：超过7天仅支持质量问题保修，型号 X200 享两年质保。" * 10
    pages = [
        PageContent(page_no=1, text="第一页条款：产品签收后7天内支持无理由退货。" * 10),
        PageContent(page_no=2, text=page2_text),
    ]
    parents = build_parent_child_chunks(
        pages,
        parent_size=260,
        parent_overlap=40,
        child_size=100,
        child_overlap=20,
    )
    assert len(parents) >= 2
    assert parents[0].page_start == 1
    assert parents[-1].page_end == 2
    for parent in parents:
        assert parent.children
        for child in parent.children:
            assert parent.page_start <= child.page_start <= child.page_end <= parent.page_end
            assert child.fts_text
