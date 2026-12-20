from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class KnowledgeBaseCreateRequest(BaseModel):
    """创建知识库请求参数。"""

    code: str = Field(..., min_length=1, max_length=64, description="租户内唯一可读标识")
    name: str = Field(..., min_length=1, max_length=128, description="知识库展示名称")
    description: str = Field(default="", max_length=1000, description="知识库说明")
    embedding_model: str | None = Field(default=None, description="可选，默认使用系统配置")
    embedding_dim: int | None = Field(default=None, description="可选，需与系统配置一致")
    chunk_config: dict[str, Any] = Field(default_factory=dict, description="父子切片覆盖配置")


class KnowledgeBaseResponse(BaseModel):
    """知识库元信息响应结构。"""

    id: str
    tenant_id: str
    code: str
    name: str
    description: str
    embedding_model: str
    embedding_dim: int
    chunk_config: dict[str, Any]
    created_at: datetime
    updated_at: datetime


class DocumentResponse(BaseModel):
    """知识库文档元信息响应结构。"""

    id: str
    tenant_id: str
    kb_id: str
    title: str
    file_name: str
    file_type: str
    file_size: int
    file_hash: str
    page_count: int | None = None
    status: str
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime


class RetrieveRequest(BaseModel):
    """混合检索调试接口请求参数。"""

    query: str = Field(..., min_length=1, max_length=2000, description="用户检索问题")
    knowledge_base_ids: list[str] = Field(
        default_factory=list,
        description="限定检索的知识库 ID 或 code 列表；为空时检索当前租户全部知识库",
    )
    top_k: int | None = Field(default=None, ge=1, le=20, description="返回父切片数量上限")


class RetrievedChunk(BaseModel):
    """混合检索命中的父切片结果。"""

    parent_id: str
    doc_id: str
    kb_id: str
    title: str
    page_start: int | None = None
    page_end: int | None = None
    content: str
    cosine_score: float = 0.0
    fts_score: float = 0.0
    trgm_score: float = 0.0
    rrf_score: float = 0.0


class RetrieveResponse(BaseModel):
    """混合检索结果集合，包含是否触发低分拒答的判定。"""

    query: str
    low_relevance: bool
    items: list[RetrievedChunk]


class CitationSource(BaseModel):
    """SSE citation 事件与同步响应共用的溯源引用条目。"""

    index: int
    doc_id: str
    title: str
    page: int | None = None
    page_end: int | None = None
    snippet: str


class RunRequest(BaseModel):
    """Step 1.1 极简版 Run 对话请求（契约与 Step 1.2 保持一致）。"""

    query: str = Field(..., min_length=1, max_length=4000, description="用户提问内容")
    stream: bool = Field(default=True, description="是否以 SSE 结构化流式返回")
    knowledge_base_ids: list[str] = Field(
        default_factory=list,
        description="限定检索的知识库 ID 或 code 列表",
    )
    top_k: int | None = Field(default=None, ge=1, le=20, description="检索父切片条数")
    extra_context: dict[str, Any] = Field(default_factory=dict, description="透传扩展上下文")


class RunResponse(BaseModel):
    """非流式 Run 对话返回结构。"""

    run_id: str
    status: str
    answer: str
    refused: bool
    citations: list[CitationSource]
