-- =============================================================================
-- agent-engine-python Step 1 初始化 DDL (PostgreSQL 16+)
-- 覆盖演进阶段：Step 1.1（生产级知识库） + Step 1.2（智能客服与业务工具闭环）
-- 注意：若默认 Embedding 模型维度非 1024，请在首次建表前调整 VECTOR(1024)
-- =============================================================================

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- -----------------------------------------------------------------------------
-- 1. knowledge_bases：知识库元信息表 (Step 1.1)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS knowledge_bases (
    id              VARCHAR(64)  PRIMARY KEY,                   -- kb_<ULID>
    tenant_id       VARCHAR(64)  NOT NULL,
    code            VARCHAR(64)  NOT NULL,                      -- 租户内可读标识，如 policy_01
    name            VARCHAR(128) NOT NULL,                      -- 展示名称（不要求唯一）
    description     TEXT         NOT NULL DEFAULT '',
    embedding_model VARCHAR(128) NOT NULL,
    embedding_dim   INT          NOT NULL,                      -- 创建时与系统全局配置硬校验
    chunk_config    JSONB        NOT NULL DEFAULT '{}'::jsonb,  -- 父/子切片大小与重叠配置
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_knowledge_bases_tenant_code UNIQUE (tenant_id, code)
);

CREATE INDEX IF NOT EXISTS idx_knowledge_bases_tenant_created
    ON knowledge_bases (tenant_id, created_at DESC);

-- -----------------------------------------------------------------------------
-- 2. kb_documents：文档主表 (Step 1.1)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS kb_documents (
    id              VARCHAR(64)  PRIMARY KEY,                   -- doc_<ULID>
    tenant_id       VARCHAR(64)  NOT NULL,
    kb_id           VARCHAR(64)  NOT NULL REFERENCES knowledge_bases(id) ON DELETE CASCADE,
    title           VARCHAR(255) NOT NULL,
    file_name       VARCHAR(255) NOT NULL,
    file_type       VARCHAR(32)  NOT NULL,                      -- pdf / docx / md / txt
    file_size       BIGINT       NOT NULL DEFAULT 0,
    file_hash       VARCHAR(64)  NOT NULL,                      -- SHA-256
    storage_uri     TEXT         NOT NULL DEFAULT '',
    page_count      INT,
    status          VARCHAR(32)  NOT NULL DEFAULT 'pending',    -- pending / parsing / ready / failed
    error_message   TEXT,
    metadata        JSONB        NOT NULL DEFAULT '{}'::jsonb,
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    CONSTRAINT ck_kb_documents_status
        CHECK (status IN ('pending', 'parsing', 'ready', 'failed'))
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_kb_docs_active_hash
    ON kb_documents (tenant_id, kb_id, file_hash)
    WHERE status <> 'failed';

CREATE INDEX IF NOT EXISTS idx_kb_documents_tenant_kb_created
    ON kb_documents (tenant_id, kb_id, created_at DESC);

-- -----------------------------------------------------------------------------
-- 3. kb_parent_chunks：父切片表（上下文召回单元） (Step 1.1)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS kb_parent_chunks (
    id              VARCHAR(64)  PRIMARY KEY,                   -- pchunk_<ULID>
    tenant_id       VARCHAR(64)  NOT NULL,
    kb_id           VARCHAR(64)  NOT NULL,
    doc_id          VARCHAR(64)  NOT NULL REFERENCES kb_documents(id) ON DELETE CASCADE,
    chunk_index     INT          NOT NULL,
    page_start      INT,                                        -- 起始页码（1-based）
    page_end        INT,                                        -- 结束页码（单页时等于 page_start）
    section_title   VARCHAR(255),
    content         TEXT         NOT NULL,
    token_count     INT,
    metadata        JSONB        NOT NULL DEFAULT '{}'::jsonb,
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_kb_parent_chunks_tenant_doc_idx
    ON kb_parent_chunks (tenant_id, doc_id, chunk_index);

-- -----------------------------------------------------------------------------
-- 4. kb_child_chunks：子切片与混合检索表 (Step 1.1)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS kb_child_chunks (
    id              VARCHAR(64)  PRIMARY KEY,                   -- chunk_<ULID>
    tenant_id       VARCHAR(64)  NOT NULL,
    kb_id           VARCHAR(64)  NOT NULL,
    doc_id          VARCHAR(64)  NOT NULL,                      -- 冗余查询列，不建双路径级联外键
    parent_id       VARCHAR(64)  NOT NULL REFERENCES kb_parent_chunks(id) ON DELETE CASCADE,
    chunk_index     INT          NOT NULL,
    page_start      INT,
    page_end        INT,
    content         TEXT         NOT NULL,
    embedding       VECTOR(1024) NOT NULL,
    fts_vector      TSVECTOR     NOT NULL,                      -- Python 侧 jieba 分词后写入 simple tsvector
    metadata        JSONB        NOT NULL DEFAULT '{}'::jsonb,
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_kb_child_chunks_embedding_hnsw
    ON kb_child_chunks USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_kb_child_chunks_fts_gin
    ON kb_child_chunks USING gin (fts_vector);

CREATE INDEX IF NOT EXISTS idx_kb_child_chunks_content_trgm
    ON kb_child_chunks USING gin (content gin_trgm_ops);

CREATE INDEX IF NOT EXISTS idx_kb_child_chunks_tenant_kb
    ON kb_child_chunks (tenant_id, kb_id);

CREATE INDEX IF NOT EXISTS idx_kb_child_chunks_parent_id
    ON kb_child_chunks (parent_id);

CREATE INDEX IF NOT EXISTS idx_kb_child_chunks_doc_id
    ON kb_child_chunks (doc_id);

-- -----------------------------------------------------------------------------
-- 5. registered_tools：工具注册表 (Step 1.2，兼容 Step 2.3 MCP)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS registered_tools (
    id                VARCHAR(64)  PRIMARY KEY,
    tenant_id         VARCHAR(64)  NOT NULL,
    client_id         VARCHAR(128) NOT NULL,
    tool_type         VARCHAR(32)  NOT NULL DEFAULT 'java_callback',
    name              VARCHAR(128) NOT NULL,
    description       TEXT         NOT NULL,
    callback_url      TEXT,
    risk_level        VARCHAR(16)  NOT NULL DEFAULT 'low',
    parameters_schema JSONB        NOT NULL DEFAULT '{}'::jsonb,
    enabled           BOOLEAN      NOT NULL DEFAULT TRUE,
    last_synced_at    TIMESTAMPTZ,
    created_at        TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at        TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_registered_tools_tenant_name UNIQUE (tenant_id, name),
    CONSTRAINT ck_registered_tools_type
        CHECK (tool_type IN ('java_callback', 'builtin', 'mcp')),
    CONSTRAINT ck_registered_tools_risk
        CHECK (risk_level IN ('low', 'medium', 'high'))
);

CREATE INDEX IF NOT EXISTS idx_registered_tools_tenant_client
    ON registered_tools (tenant_id, client_id, enabled);

-- -----------------------------------------------------------------------------
-- 6. skills：业务技能与 SOP 定义表 (Step 1.2)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS skills (
    id               VARCHAR(64)  PRIMARY KEY,
    tenant_id        VARCHAR(64)  NOT NULL,
    code             VARCHAR(64)  NOT NULL,
    name             VARCHAR(128) NOT NULL,
    description      TEXT         NOT NULL,
    sop_prompt       TEXT         NOT NULL,
    bound_tool_names JSONB        NOT NULL DEFAULT '[]'::jsonb,
    default_kb_ids   JSONB        NOT NULL DEFAULT '[]'::jsonb,
    version          INT          NOT NULL DEFAULT 1,
    enabled          BOOLEAN      NOT NULL DEFAULT TRUE,
    created_at       TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at       TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_skills_tenant_code UNIQUE (tenant_id, code)
);

CREATE INDEX IF NOT EXISTS idx_skills_tenant_enabled
    ON skills (tenant_id, enabled);

-- -----------------------------------------------------------------------------
-- 7. agent_runs：运行实例与用量审计主表 (Step 1.2)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS agent_runs (
    id            VARCHAR(64)  PRIMARY KEY,
    tenant_id     VARCHAR(64)  NOT NULL,
    user_id       VARCHAR(64),
    session_id    VARCHAR(64)  NOT NULL,
    trace_id      VARCHAR(64),
    query         TEXT         NOT NULL,
    final_answer  TEXT,
    status        VARCHAR(32)  NOT NULL DEFAULT 'running',
    loaded_skills JSONB        NOT NULL DEFAULT '[]'::jsonb,
    citations     JSONB        NOT NULL DEFAULT '[]'::jsonb,
    usage         JSONB        NOT NULL DEFAULT '{}'::jsonb,
    error_code    INT,
    error_message TEXT,
    extra_context JSONB        NOT NULL DEFAULT '{}'::jsonb,
    created_at    TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at    TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    finished_at   TIMESTAMPTZ,
    CONSTRAINT ck_agent_runs_status
        CHECK (status IN ('running', 'awaiting_approval', 'completed', 'cancelled', 'failed'))
);

CREATE INDEX IF NOT EXISTS idx_agent_runs_tenant_session_created
    ON agent_runs (tenant_id, session_id, created_at ASC);

CREATE INDEX IF NOT EXISTS idx_agent_runs_tenant_trace
    ON agent_runs (tenant_id, trace_id);

CREATE INDEX IF NOT EXISTS idx_agent_runs_tenant_status
    ON agent_runs (tenant_id, status);

-- -----------------------------------------------------------------------------
-- 8. tool_invocations：工具调用与 HITL 审批记录表 (Step 1.2 + Step 2.1)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS tool_invocations (
    id                 VARCHAR(64)  PRIMARY KEY,
    tenant_id          VARCHAR(64)  NOT NULL,
    run_id             VARCHAR(64)  NOT NULL REFERENCES agent_runs(id) ON DELETE CASCADE,
    session_id         VARCHAR(64)  NOT NULL,
    tool_name          VARCHAR(128) NOT NULL,
    tool_type          VARCHAR(32)  NOT NULL,
    risk_level         VARCHAR(16)  NOT NULL DEFAULT 'low',
    arguments          JSONB        NOT NULL DEFAULT '{}'::jsonb,
    modified_arguments JSONB,
    status             VARCHAR(32)  NOT NULL DEFAULT 'running',
    approval_comment   TEXT,
    approved_by        VARCHAR(64),
    expires_at         TIMESTAMPTZ,
    result_summary     JSONB,
    latency_ms         INT,
    error_message      TEXT,
    created_at         TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at         TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    CONSTRAINT ck_tool_invocations_status
        CHECK (status IN ('pending_approval', 'approved', 'rejected', 'running', 'succeeded', 'failed'))
);

CREATE INDEX IF NOT EXISTS idx_tool_invocations_tenant_run
    ON tool_invocations (tenant_id, run_id, created_at ASC);

CREATE INDEX IF NOT EXISTS idx_tool_invocations_tenant_status
    ON tool_invocations (tenant_id, status);
