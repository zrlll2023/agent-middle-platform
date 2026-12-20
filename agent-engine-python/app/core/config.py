from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """引擎全局配置，统一从环境变量与 .env 读取。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "dev"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"

    # 演示期默认租户；生产环境应要求请求头显式传 X-Tenant-Id
    default_tenant_id: str = "demo_tenant"

    # PostgreSQL 16+ (agent_engine)
    database_url: str = "postgresql://postgres:postgres@localhost:5432/agent_engine"
    db_pool_min_size: int = 2
    db_pool_max_size: int = 10

    # Redis
    redis_url: str = "redis://localhost:6379/0"

    # OpenAI 兼容 Chat LLM 配置
    llm_api_base: str = ""
    llm_api_key: str = ""
    llm_model: str = "qwen-plus"
    llm_timeout_seconds: float = 60.0

    # OpenAI 兼容 Embedding 配置（api_base/api_key 留空时回退至 llm_*）
    embedding_api_base: str = ""
    embedding_api_key: str = ""
    embedding_model: str = "text-embedding-v3"
    embedding_dim: int = 1024
    embedding_batch_size: int = 16
    embedding_max_retries: int = 3
    embedding_retry_base_seconds: float = 1.0

    # 兼容传统 OPENAI_* 环境变量兜底
    openai_api_base: str = ""
    openai_api_key: str = ""

    # RAG 切片与混合检索参数
    rag_parent_chunk_size: int = 800
    rag_parent_chunk_overlap: int = 100
    rag_child_chunk_size: int = 250
    rag_child_chunk_overlap: int = 40
    rag_recall_limit: int = 20
    rag_default_top_k: int = 5
    rag_rrf_k: int = 60
    rag_min_cosine_score: float = 0.35
    rag_trgm_enabled: bool = True
    rag_trgm_min_token_length: int = 3

    # 本地文档存储路径与上传大小限制（单位 MB）
    storage_local_dir: str = "./data/uploads"
    max_upload_file_size_mb: int = 20

    # OpenTelemetry
    otel_enabled: bool = True
    otel_service_name: str = "agent-engine-python"

    def resolve_llm_endpoint(self) -> tuple[str, str, str]:
        """解析 Chat LLM 的 (model, api_base, api_key)，按优先级回退兼容配置。"""
        api_base = self.llm_api_base or self.openai_api_base
        api_key = self.llm_api_key or self.openai_api_key
        return self.llm_model, api_base, api_key

    def resolve_embedding_endpoint(self) -> tuple[str, str, str]:
        """解析 Embedding 模型的 (model, api_base, api_key)，留空时复用 LLM 配置。"""
        api_base = self.embedding_api_base or self.llm_api_base or self.openai_api_base
        api_key = self.embedding_api_key or self.llm_api_key or self.openai_api_key
        return self.embedding_model, api_base, api_key


@lru_cache
def get_settings() -> Settings:
    """返回进程级缓存的配置单例。"""
    return Settings()
