from pathlib import Path
from types import SimpleNamespace

import docx
import pytest

from app.core.errors import AppException, ErrorCode
from app.llm import client as llm_client
from app.rag.parser import detect_file_type, parse_document_pages, validate_file_content


def test_validate_file_content_blocks_spoofed_files() -> None:
    """验证文件真实头部校验：拦截空文件、伪装 PDF、伪装 DOCX 与二进制 TXT。"""
    # 1. 空文件拦截
    with pytest.raises(AppException) as empty_exc:
        validate_file_content(b"", "txt")
    assert empty_exc.value.code == ErrorCode.DOC_PARSE_FAILED

    # 2. 非法 PDF 文件头拦截
    with pytest.raises(AppException) as fake_pdf:
        validate_file_content(b"not a real pdf binary", "pdf")
    assert fake_pdf.value.code == ErrorCode.UNSUPPORTED_DOC_FORMAT

    # 3. 非法 DOCX 文件头拦截
    with pytest.raises(AppException) as fake_docx:
        validate_file_content(b"plain text renamed to docx", "docx")
    assert fake_docx.value.code == ErrorCode.UNSUPPORTED_DOC_FORMAT

    # 4. 包含空字节的二进制文件冒充 txt 拦截
    with pytest.raises(AppException) as fake_txt:
        validate_file_content(b"hello\x00world", "txt")
    assert fake_txt.value.code == ErrorCode.UNSUPPORTED_DOC_FORMAT

    # 5. 合法文件头放行
    validate_file_content(b"%PDF-1.7\n...", "pdf")
    validate_file_content(b"PK\x03\x04...", "docx")
    validate_file_content("正常中文文档内容".encode(), "md")


def test_parse_docx_extracts_paragraphs_and_tables(tmp_path: Path) -> None:
    """验证 .docx 格式识别以及正文段落与表格内容的完整提取。"""
    assert detect_file_type("2026报销制度.DOCX") == "docx"

    # 用 python-docx 在临时目录生成一个包含段落和表格的真实 Word 文件
    word_path = tmp_path / "policy.docx"
    document = docx.Document()
    document.add_paragraph("差旅住宿报销标准如下：")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "城市级别"
    table.cell(0, 1).text = "上限"
    table.cell(1, 0).text = "一线城市"
    table.cell(1, 1).text = "600元/晚"
    document.save(str(word_path))

    # 校验文件头并解析
    validate_file_content(word_path.read_bytes(), "docx")
    pages = parse_document_pages(word_path, "docx")

    assert len(pages) == 1
    assert pages[0].page_no == 1
    assert "差旅住宿报销标准如下" in pages[0].text
    assert "一线城市 | 600元/晚" in pages[0].text


async def test_embed_texts_retries_on_transient_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证 Embedding 单批遇到 429 瞬时限流时会自动退避重试并最终成功。"""

    class FakeRateLimitError(Exception):
        status_code = 429

    call_count = 0

    async def fake_aembedding(**kwargs: object) -> SimpleNamespace:
        nonlocal call_count
        call_count += 1
        if call_count < 2:
            raise FakeRateLimitError("rate limit exceeded")
        return SimpleNamespace(data=[{"index": 0, "embedding": [0.1] * 4}])

    async def fake_sleep(_seconds: float) -> None:
        return None

    fake_settings = SimpleNamespace(
        resolve_embedding_endpoint=lambda: ("text-embedding-v3", "http://mock", "sk-test"),
        llm_timeout_seconds=10.0,
        embedding_batch_size=16,
        embedding_max_retries=2,
        embedding_retry_base_seconds=0.01,
        embedding_dim=4,
    )

    monkeypatch.setattr(llm_client, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(llm_client.litellm, "aembedding", fake_aembedding)
    monkeypatch.setattr(llm_client.asyncio, "sleep", fake_sleep)

    vectors = await llm_client.embed_texts(["测试限流重试"])
    assert call_count == 2
    assert len(vectors) == 1
    assert len(vectors[0]) == 4


async def test_embed_texts_stops_immediately_on_auth_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证遇到 401 鉴权失败这类不可重试错误时立刻抛出，不浪费重试次数。"""

    class FakeAuthError(Exception):
        status_code = 401

    call_count = 0

    async def fake_aembedding(**kwargs: object) -> SimpleNamespace:
        nonlocal call_count
        call_count += 1
        raise FakeAuthError("invalid api key")

    fake_settings = SimpleNamespace(
        resolve_embedding_endpoint=lambda: ("text-embedding-v3", "http://mock", "sk-bad"),
        llm_timeout_seconds=10.0,
        embedding_batch_size=16,
        embedding_max_retries=3,
        embedding_retry_base_seconds=0.01,
        embedding_dim=4,
    )

    monkeypatch.setattr(llm_client, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(llm_client.litellm, "aembedding", fake_aembedding)

    with pytest.raises(AppException) as exc_info:
        await llm_client.embed_texts(["测试鉴权失败"])

    assert call_count == 1
    assert exc_info.value.code == ErrorCode.EMBEDDING_FAILED
    assert exc_info.value.retryable is False
