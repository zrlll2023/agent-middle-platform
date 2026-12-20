# Agent Engine — 跨语言即插即用 AI Agent 执行引擎

面向存量 Java 企业系统的 **API-First Python AI Agent 引擎**：不重复造重型 Java 管控中台，而是像数据库或检索引擎一样即插即用，通过标准 HTTP / SSE（及后续 MCP / A2A）直接为企业既有业务系统赋能知识库检索、智能客服、业务工具回调与多 Agent 协作能力。

> **设计定位**：80%+ 研发精力聚焦 Python AI 执行引擎平滑演进；本仓库中的 `demo-java` 用于**模拟企业既有 Java 业务系统**，方便端到端联调与展示 Python 引擎能力。

---

## 核心理念

* **Python 为核，API-First**：`agent-engine-python` 是唯一需要独立部署的核心服务端，对外提供标准化 REST / SSE 接口，既服务企业 Java 系统，也天然支持前端或其他语言直接调用。
* **尊重存量架构，不喧宾夺主**：成熟企业自带网关、账号体系、RBAC 权限与监控基建，本项目不强行接管企业原有架构，也不堆砌重型管控中台。
* **极简六件套，平滑演进**：全程锁定 `FastAPI + LangGraph + LiteLLM + PostgreSQL (pgvector) + Redis + OpenTelemetry`，从现实刚需（混合 RAG / 智能客服）平滑生长至多 Agent 编排与 AI Infra，不中途换框架、不引入冗余中间件。
* **Java 侧先内聚、后抽离**：第一、二大阶段将接入封装干净内聚在 `demo-java` 的 `com.agentengine.demo.agent` 包下（零业务反向依赖）；待第二大阶段完成后，再整体抽取为可对外复用的 `agent-spring-boot-starter`。

---

## 总体架构

```text
+-----------------------------------------------------------------------+
|  1. 企业既有 Java 业务系统（本项目用 demo-java 模拟，用于端到端演示）    |
|  ├── 业务入口（对话、文档上传、订单/库存查询、退款、人工审批确认）        |
|  ├── @AgentTool 标注本地业务方法                                        |
|  └── 内聚接入包 com.agentengine.demo.agent（二阶段后抽离为 Starter）     |
|       ├── AgentClient（WebClient 非阻塞消费 SSE、文件上传、审批恢复）    |
|       ├── @AgentTool 自动扫描与本地工具回调端点                         |
|       └── 统一透传 X-Tenant-Id / X-User-Id / X-Session-Id / traceparent |
+-----------------------------------+-----------------------------------+
                                    | 标准 HTTP / SSE（跨语言双向直连）
                                    v
+-----------------------------------------------------------------------+
|  2. 核心本体：Python AI 执行引擎（agent-engine-python · 唯一服务端）     |
|  ├── FastAPI + Pydantic + httpx（REST / SSE / 工具回调 / A2A）          |
|  ├── LangGraph（Agent 状态机、HITL 断点审批、Supervisor 多 Agent）      |
|  ├── LiteLLM（云端与私有化模型统一路由、分级调用）                       |
|  ├── PostgreSQL + pgvector（向量检索 + 全文检索 + 元数据 + 检查点）      |
|  ├── Redis（缓存与后期 Redis Streams 异步任务流）                       |
|  └── OpenTelemetry（跨语言全链路追踪与后期 EvalOps 数据底座）            |
+-----------------------------------------------------------------------+
```

---

## 演进路线与当前进度

| 阶段 | 里程碑 | 核心目标 | 状态 |
| :--- | :--- | :--- | :---: |
| **准备期** | **Step 0 工程底座** | Python 异步引擎骨架、PG/Redis 探针、上下文透传、统一错误码与 `demo-java` 骨架 | ✅ 已完成 |
| **一、现实赋能层** | **Step 1.1 生产级企业知识库** | PyMuPDF 解析 + 父子切片 + PG 向量/全文 RRF 混合检索 + 溯源拒答 | 🚧 下一步 |
| **一、现实赋能层** | **Step 1.2 智能客服与业务闭环** | LangGraph 意图路由、Skill 渐进加载、`@AgentTool` 反向回调、结构化 SSE | ⏳ 规划中 |
| **二、多 Agent 与互联** | **Step 2.1 状态持久化与 HITL** | `langgraph-checkpoint-postgres` 持久化、高危写操作人工审批挂起与恢复 | ⏳ 规划中 |
| **二、多 Agent 与互联** | **Step 2.2 多 Agent 分工协作** | Supervisor + Sub-graph 上下文隔离协作、Agentic RAG 自反思子图 | ⏳ 规划中 |
| **二、多 Agent 与互联** | **Step 2.3 MCP & A2A 互联** | 纵向接入标准 MCP Server 工具、横向支持 A2A 异构 Agent 协同 | ⏳ 规划中 |
| **Java 侧升级节点** | **抽取 Spring Boot Starter** | 将 `com.agentengine.demo.agent` 抽离为独立 `agent-spring-boot-starter` | ⏳ 二阶段后 |
| **三、AI Infra 层** | **Step 3.1 异步运行时与沙箱** | Redis Streams 断线续传（`Last-Event-ID`）、受限 Docker Python 数据分析沙箱 | ⏳ 规划中 |
| **三、AI Infra 层** | **Step 3.2 降本、安全与 EvalOps** | KV-Cache 降本、私有化模型切换、双向安全护栏与自动化回归评测 | ⏳ 规划中 |

---

## 目录结构

```text
agent-middle-platform/
├── agent-engine-python/         # 核心本体：独立运行的 Python AI 执行引擎
│   ├── app/
│   │   ├── api/                 # REST / SSE 路由（当前含 /health, /ready）
│   │   ├── core/                # 配置、上下文、PG/Redis 连接池、错误码、日志、OTel
│   │   ├── rag/                 # 文档解析、父子切片、混合检索与溯源（Step 1.1）
│   │   ├── agents/              # LangGraph 状态图、HITL、多 Agent（Step 1.2+）
│   │   ├── skills/              # Skill 定义与渐进加载（Step 1.2+）
│   │   ├── tools/               # Java 业务回调、MCP Client、沙箱（Step 1.2+）
│   │   ├── llm/                 # LiteLLM 多模型路由（Step 1.1+）
│   │   └── runtime/             # Redis Streams 异步任务运行时（Step 3.1）
│   ├── sql/                     # PostgreSQL 建库与编号初始化 DDL 脚本
│   ├── tests/                   # pytest 异步单元测试
│   ├── pyproject.toml           # uv 依赖与 ruff / pytest 配置
│   └── run.py                   # 本地启动入口（兼容 Windows SelectorEventLoop）
│
├── demo-java/                   # 极简演示端：模拟企业既有 Java 业务系统
│   ├── src/main/java/com/agentengine/demo/
│   │   ├── agent/               # 内聚接入包（零业务反向依赖，二阶段后抽离为 Starter）
│   │   │   ├── config/          # AgentEngineProperties & WebClient 装配
│   │   │   ├── client/          # AgentClient（HTTP/SSE 客户端）
│   │   │   └── tool/            # @AgentTool 注解与回调端点
│   │   └── DemoJavaApplication.java
│   └── pom.xml
│
└── docs/                        # 架构、路线图、接口契约、表结构与版本基线文档
    └── README.md                # 文档导航索引
```

---

## 快速开始

### 1. 环境要求

* **Python**: `3.12.x` + [uv](https://docs.astral.sh/uv/)（`>=0.9`）
* **Java**: JDK `17` + Maven `3.9+`
* **PostgreSQL**: `16+`（推荐 `18`，需启用 `pgvector >= 0.8.0` 与 `pg_trgm` 扩展）
* **Redis**: `7.0+`

### 2. 初始化数据库

确保本地 PostgreSQL 与 Redis 已启动，依次执行建库与 Step 1 初始化脚本：

```bash
psql -U postgres -f agent-engine-python/sql/000_create_database.sql
psql -U postgres -d agent_engine -f agent-engine-python/sql/001_init_step1.sql
```

### 3. 启动 Python 核心引擎

```bash
cd agent-engine-python

# 复制环境变量模板并按需修改数据库连接、Redis 地址与模型 Key
cp .env.example .env

# 安装依赖并启动服务（默认监听 8000 端口）
uv sync
uv run python run.py
```

验证服务存活与依赖就绪：

```bash
curl http://localhost:8000/health
curl http://localhost:8000/ready
```

运行单元测试与代码检查：

```bash
uv run pytest
uv run ruff check .
```

### 4. 启动 Java 演示端

```bash
cd demo-java
mvn spring-boot:run
```
