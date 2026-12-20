from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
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

    # PostgreSQL 18 (agent_engine)
    database_url: str = "postgresql://postgres:postgres@localhost:5432/agent_engine"
    db_pool_min_size: int = 2
    db_pool_max_size: int = 10

    # Redis 8
    redis_url: str = "redis://localhost:6379/0"

    # Embedding 与默认模型配置（Step 1.1）
    embedding_model: str = "text-embedding-v3"
    embedding_dim: int = 1024
    default_llm_model: str = "qwen-plus"

    # 本地文档存储路径
    storage_local_dir: str = "./data/uploads"

    # OpenTelemetry
    otel_enabled: bool = True
    otel_service_name: str = "agent-engine-python"


@lru_cache
def get_settings() -> Settings:
    return Settings()
