import hashlib
from dataclasses import dataclass
from pathlib import Path

import docx
import pymupdf

from app.core.errors import AppException, ErrorCode

# 当前阶段允许上传的文档后缀集合（支持 PDF、Word docx、Markdown、纯文本）
SUPPORTED_FILE_TYPES = {"pdf", "docx", "md", "txt"}


@dataclass(frozen=True)
class PageContent:
    """表示文档中提取出的某一页纯文本（@dataclass 相当于 Java 的 record / POJO）。"""

    page_no: int
    text: str


def detect_file_type(filename: str) -> str:
    """从文件名中提取后缀并校验是否为受支持的格式（pdf / docx / md / txt）。"""
    # Path(filename).suffix 会拿到 ".PDF" 这样的后缀，再转小写并去掉开头的点
    suffix = Path(filename).suffix.lower().lstrip(".")
    if suffix not in SUPPORTED_FILE_TYPES:
        display_ext = suffix if suffix else "unknown"
        raise AppException(
            ErrorCode.UNSUPPORTED_DOC_FORMAT,
            f"不支持的文档格式：.{display_ext}，当前仅支持 pdf/docx/md/txt",
            http_status=400,
        )
    return suffix


def validate_file_content(file_bytes: bytes, file_type: str) -> None:
    """校验上传文件的真实内容特征，拦截空文件和伪装后缀的非法文件。

    校验规则：
    - 禁止空文件（0 字节）；
    - pdf 必须以标准魔数 b"%PDF-" 开头；
    - docx 本质是 ZIP 压缩包，必须以 b"PK\\x03\\x04" 开头；
    - md / txt 不能包含空字节（\\x00），防止二进制文件改后缀绕过。
    """
    if not file_bytes:
        raise AppException(
            ErrorCode.DOC_PARSE_FAILED,
            "上传的文档内容为空，无法解析",
            http_status=400,
        )

    if file_type == "pdf" and not file_bytes.startswith(b"%PDF-"):
        raise AppException(
            ErrorCode.UNSUPPORTED_DOC_FORMAT,
            "文件内容校验失败：该文件不是有效的 PDF 文档（缺少 %PDF- 文件头）",
            http_status=400,
        )

    if file_type == "docx" and not file_bytes.startswith(b"PK\x03\x04"):
        raise AppException(
            ErrorCode.UNSUPPORTED_DOC_FORMAT,
            "文件内容校验失败：该文件不是有效的 DOCX 文档（缺少 ZIP 文件头）",
            http_status=400,
        )

    if file_type in {"md", "txt"} and b"\x00" in file_bytes[:4096]:
        raise AppException(
            ErrorCode.UNSUPPORTED_DOC_FORMAT,
            "文件内容校验失败：检测到二进制内容，疑似非纯文本文件",
            http_status=400,
        )


def compute_sha256(data: bytes) -> str:
    """计算文件字节流的 SHA-256 哈希值（64 位十六进制字符串），用于判断重复上传。"""
    return hashlib.sha256(data).hexdigest()


def parse_document_pages(file_path: Path, file_type: str) -> list[PageContent]:
    """根据文件类型解析本地文档，返回按页拆分好的非空文本列表。

    注意：文件读取和 PDF/DOCX 解析属于同步耗时操作，
    外层必须通过 asyncio.to_thread() 在线程池中调用。
    """
    try:
        if file_type == "pdf":
            return _parse_pdf_pages(file_path)
        if file_type == "docx":
            return _parse_docx_file(file_path)
        if file_type in {"md", "txt"}:
            return _parse_text_file(file_path)
    except AppException:
        raise
    except Exception as exc:
        raise AppException(
            ErrorCode.DOC_PARSE_FAILED,
            f"文档解析失败：{exc}",
            http_status=500,
        ) from exc

    raise AppException(
        ErrorCode.UNSUPPORTED_DOC_FORMAT,
        f"不支持的文档格式：{file_type}",
        http_status=400,
    )


def _parse_pdf_pages(file_path: Path) -> list[PageContent]:
    """使用 PyMuPDF 逐页提取 PDF 文本，页码从 1 开始计数，自动跳过空白页。"""
    pages: list[PageContent] = []
    # with 语句相当于 Java 的 try-with-resources，离开代码块后自动关闭 PDF 文件句柄
    with pymupdf.open(file_path) as doc:
        # enumerate(doc, start=1) 会在遍历的同时自动提供从 1 开始的页码 idx
        for idx, page in enumerate(doc, start=1):
            raw_text = page.get_text("text") or ""
            cleaned = raw_text.strip()
            if cleaned:
                pages.append(PageContent(page_no=idx, text=cleaned))
    return pages


def _parse_docx_file(file_path: Path) -> list[PageContent]:
    """使用 python-docx 提取 Word(.docx) 文档中的正文段落与表格文本，统一记为第 1 页。

    说明：Word 文档没有固定物理页码（排版随字体/纸张变化），
    因此整篇合并为第 1 页交由父子切片器切分。
    """
    word_doc = docx.Document(str(file_path))
    blocks: list[str] = []

    # 1. 提取正文中的非空段落
    for paragraph in word_doc.paragraphs:
        text = paragraph.text.strip()
        if text:
            blocks.append(text)

    # 2. 提取表格中的每一行单元格（常见于报销标准、产品参数表、报错码对照表）
    for table in word_doc.tables:
        for row in table.rows:
            cell_texts: list[str] = []
            for cell in row.cells:
                cleaned_cell = cell.text.strip().replace("\n", " ")
                if cleaned_cell:
                    cell_texts.append(cleaned_cell)
            if cell_texts:
                blocks.append(" | ".join(cell_texts))

    joined = "\n\n".join(blocks).strip()
    if not joined:
        return []
    return [PageContent(page_no=1, text=joined)]


def _parse_text_file(file_path: Path) -> list[PageContent]:
    """读取 Markdown 或纯文本文件，优先按 UTF-8 解码，失败时兜底用 GBK，统一记为第 1 页。"""
    raw_bytes = file_path.read_bytes()
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text = raw_bytes.decode("gbk", errors="ignore")

    cleaned = text.strip()
    if not cleaned:
        return []
    return [PageContent(page_no=1, text=cleaned)]
