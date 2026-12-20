import re
from dataclasses import dataclass

import jieba

from app.rag.parser import PageContent

# 切分文本时优先寻找的自然边界（优先段落换行，其次中英文句末标点）
_BOUNDARY_CHARS = ("\n\n", "\n", "。", "！", "？", ".", "!", "?", "；", ";")
# 匹配中英文与数字词项，用于过滤纯标点符号
_FTS_TOKEN_RE = re.compile(r"[0-9a-zA-Z\u4e00-\u9fff]+")
# 匹配带连字符或下划线的完整编码（如 ORD-20261219、ERR_504），避免被分词器拆散
_COMPOUND_CODE_RE = re.compile(r"[0-9a-zA-Z]+(?:[-_][0-9a-zA-Z]+)+")


@dataclass(frozen=True)
class ChildChunkData:
    """待入库的子切片数据（粒度小、用于向量与关键词精确匹配）。"""

    chunk_index: int
    page_start: int
    page_end: int
    content: str
    fts_text: str


@dataclass(frozen=True)
class ParentChunkData:
    """待入库的父切片数据（粒度大、命中子切片后把完整父段落喂给大模型）。"""

    chunk_index: int
    page_start: int
    page_end: int
    content: str
    children: list[ChildChunkData]


def segment_for_fts(text: str) -> str:
    """把文本分成空格分隔的词串，供 PostgreSQL 全文检索（simple tsvector）使用。

    处理步骤：
    1. 先用正则抽出完整的订单号/型号/报错码（如 ORD-20261219），防止被分词拆断；
    2. 再用 jieba 对全文做中文搜索分词，去掉标点符号；
    3. 按出现顺序去重后，用空格拼成一条字符串返回。
    """
    unique_tokens: list[str] = []
    seen: set[str] = set()

    # 1. 提取完整复合编码（全部转小写，查询时也转小写，实现大小写不敏感匹配）
    for code in _COMPOUND_CODE_RE.findall(text):
        lower_code = code.lower()
        if lower_code not in seen:
            seen.add(lower_code)
            unique_tokens.append(lower_code)

    # 2. 用 jieba 做中文搜索引擎模式分词，只保留中英文与数字
    for raw_token in jieba.cut_for_search(text):
        cleaned = raw_token.strip().lower()
        if not cleaned:
            continue
        for matched in _FTS_TOKEN_RE.findall(cleaned):
            if matched and matched not in seen:
                seen.add(matched)
                unique_tokens.append(matched)

    # 3. 用空格拼接成最终词串（例如 "ord-20261219 订单 退货"）
    return " ".join(unique_tokens)


def split_text_spans(text: str, chunk_size: int, overlap: int) -> list[tuple[int, int]]:
    """把一段长文本按窗口大小和重叠长度滑动切分，返回每一段的 (起始下标, 结束下标) 列表。

    参数：
        text: 待切分的原文。
        chunk_size: 每段目标最大字符数。
        overlap: 相邻两段之间保留的重叠字符数（防止关键信息刚好落在切分缝隙里）。
    """
    length = len(text)
    if length == 0:
        return []

    # 1. 保护性约束：窗口至少 50 字，重叠不超过窗口的一半，防止死循环
    safe_size = max(50, chunk_size)
    safe_overlap = max(0, min(overlap, safe_size // 2))

    # 2. 滑动窗口从头往后切，尽量落在段落或句号边界上
    spans: list[tuple[int, int]] = []
    start = 0
    while start < length:
        end = min(start + safe_size, length)
        if end < length:
            end = _find_natural_cut(text, start, end)

        spans.append((start, end))
        if end >= length:
            break

        # 下一段起点往回退 overlap 个字符，同时保证至少前进 1 个字符
        start = max(end - safe_overlap, start + 1)

    return spans


def _find_natural_cut(text: str, start: int, end: int) -> int:
    """在当前切片窗口的后半段寻找换行或句号作为切分点，尽量不把一句话截成两半。"""
    search_from = start + (end - start) // 2
    for sep in _BOUNDARY_CHARS:
        # rfind 从右往左找分隔符，尽量让切片接近目标长度
        pos = text.rfind(sep, search_from, end)
        if pos != -1:
            return pos + len(sep)
    return end


def _resolve_page_range(
    span_start: int,
    span_end: int,
    page_ranges: list[tuple[int, int, int]],
) -> tuple[int, int]:
    """根据切片在全文中的起止字符下标，反查它跨越了文档的哪几页，返回 (起始页, 结束页)。"""
    matched_pages: list[int] = []
    for page_no, p_start, p_end in page_ranges:
        # 只要两个区间有交集，就说明这段切片落在该页上
        if p_end > span_start and p_start < span_end:
            matched_pages.append(page_no)

    if not matched_pages:
        first_page = page_ranges[0][0]
        return first_page, first_page

    # matched_pages[0] 是第一项，matched_pages[-1] 在 Python 里表示最后一项
    return matched_pages[0], matched_pages[-1]


def build_parent_child_chunks(
    pages: list[PageContent],
    *,
    parent_size: int = 800,
    parent_overlap: int = 100,
    child_size: int = 250,
    child_overlap: int = 40,
) -> list[ParentChunkData]:
    """将按页提取的文档内容切分为“父切片 + 子切片”两层结构，并精确记录每一块的起止页码。

    核心步骤：
    1. 把所有页面拼接成一篇连续全文，同时记录每一页在全文里的起止字符位置；
    2. 先按较大窗口把全文切成父切片，反查父切片覆盖的页码；
    3. 在每个父切片内部再按小窗口切成子切片，换算绝对页码并生成全文分词串。
    """
    if not pages:
        return []

    # 1. 拼接多页正文，建立 (页码, 起始下标, 结束下标) 对照表
    full_parts: list[str] = []
    page_ranges: list[tuple[int, int, int]] = []
    cursor = 0

    for page in pages:
        cleaned = page.text.strip()
        if not cleaned:
            continue
        if full_parts:
            full_parts.append("\n\n")
            cursor += 2
        p_start = cursor
        full_parts.append(cleaned)
        cursor += len(cleaned)
        page_ranges.append((page.page_no, p_start, cursor))

    full_text = "".join(full_parts)
    if not full_text:
        return []

    # 2. 先切出父切片（大段上下文）
    parents: list[ParentChunkData] = []
    parent_spans = split_text_spans(full_text, parent_size, parent_overlap)

    for p_idx, (p_start, p_end) in enumerate(parent_spans):
        parent_text = full_text[p_start:p_end].strip()
        if not parent_text:
            continue
        p_page_start, p_page_end = _resolve_page_range(p_start, p_end, page_ranges)

        # 3. 在当前父切片内部再切出子切片（小块精准索引）
        child_spans = split_text_spans(parent_text, child_size, child_overlap)
        children: list[ChildChunkData] = []

        for c_idx, (c_start, c_end) in enumerate(child_spans):
            child_text = parent_text[c_start:c_end].strip()
            if not child_text:
                continue

            # 把子块在父块里的相对位置，加上父块起点 p_start，换算成全文绝对位置
            abs_c_start = p_start + c_start
            abs_c_end = p_start + c_end
            c_page_start, c_page_end = _resolve_page_range(abs_c_start, abs_c_end, page_ranges)

            children.append(
                ChildChunkData(
                    chunk_index=c_idx,
                    page_start=c_page_start,
                    page_end=c_page_end,
                    content=child_text,
                    fts_text=segment_for_fts(child_text),
                )
            )

        if children:
            parents.append(
                ParentChunkData(
                    chunk_index=p_idx,
                    page_start=p_page_start,
                    page_end=p_page_end,
                    content=parent_text,
                    children=children,
                )
            )

    return parents
