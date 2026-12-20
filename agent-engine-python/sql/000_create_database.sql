-- =============================================================================
-- 数据库创建脚本 (PostgreSQL 16)
-- 数据库名称：agent_engine
-- 说明：仅需以超级用户（如 postgres）执行一次；执行后再连接到 agent_engine 库
--       运行 001_init_step1.sql
-- =============================================================================

CREATE DATABASE agent_engine
    WITH
    ENCODING = 'UTF8'
    TEMPLATE = template0;

COMMENT ON DATABASE agent_engine IS 'agent-engine-python 核心数据库（Step 1 知识库、工具、技能与运行记录）';
