"""
项目统一配置。

设计目的
--------
原项目直接在各处 `os.getenv(...)`，缺少统一入口，导致：
1. 默认值散落，换 Windows/本地 SQLite 时要改很多文件；
2. 无法在评测时通过一组配置复现实验；
3. 不知道当前跑的是 v1 还是 v2 策略。

这里用 pydantic-settings 做一层薄配置：
- `.env` 仍然兼容原有变量；
- 新增 `DB_BACKEND / RAG_* / CONTEXT_STRATEGY / MEMORY_STRATEGY / PROMPT_VERSION`
  等开关，评测和迭代时只改环境变量或 `config/app.yaml`；
- 所有路径默认落在项目根目录 `data/` 下，避免写死 Windows 绝对路径。

注意：这是新增文件，不替换原实现。原代码如果继续用 `os.getenv` 也能跑。
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# app/config.py -> parents[1] = 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# pydantic-settings 只把 .env 读进 Settings，不会写回 os.environ。
# 很多旧工具/第三方 SDK 仍然用 os.getenv，所以这里显式加载一次，保证两套方式一致。
load_dotenv(PROJECT_ROOT / ".env")


class Settings(BaseSettings):
    """项目运行配置。

    环境变量名与字段名大小写不敏感，例如 `DB_BACKEND` 对应 `db_backend`。
    未在 `.env` 中出现的字段使用默认值，因此本地 SQLite 模式可以零配置启动。
    """

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Local mode starts tasks in the API process. Redis workers share a namespace.
    task_backend: Literal["local", "redis"] = "local"
    redis_url: str = Field(default="redis://127.0.0.1:6379/0", repr=False)
    task_namespace: str = Field(default="deepsearch", pattern=r"^[a-zA-Z0-9_-]+$")
    task_submissions_per_minute: int = Field(default=0, ge=0)
    task_model_concurrency: int = Field(default=4, ge=1)
    task_capacity: int = Field(default=64, ge=1)
    task_retention_seconds: int = Field(default=86400, ge=60)

    # ---- 基础路径 ----
    data_dir: Path = PROJECT_ROOT / "data"
    output_dir: Path = PROJECT_ROOT / "app" / "output"
    updated_dir: Path = PROJECT_ROOT / "app" / "updated"

    # ---- 业务数据库 ----
    # sqlite：零依赖，默认；mysql：保留原项目能力，作为可选后端
    db_backend: Literal["sqlite", "mysql"] = "sqlite"
    sqlite_path: Path = PROJECT_ROOT / "data" / "local.db"

    mysql_host: str = "localhost"
    mysql_port: int = 3307
    mysql_user: str | None = None
    mysql_password: str | None = None
    mysql_database: str = "deepsearch_db"
    mysql_charset: str = "utf8mb4"
    mysql_collation: str = "utf8mb4_unicode_ci"
    mysql_sql_mode: str = "TRADITIONAL"
    sql_max_rows: int = 200
    sql_timeout_seconds: int = 10

    # ---- 本地 RAG ----
    rag_index_dir: Path = PROJECT_ROOT / "data" / "index"
    rag_corpus_dir: Path = PROJECT_ROOT / "docs" / "knowledge_base"
    rag_version: Literal["v1", "v2", "v3"] = "v2"
    # auto：优先智谱 embedding，失败后自动降级到离线 hash；hash：完全离线
    embedding_backend: Literal["auto", "local", "zhipu", "hash"] = "auto"
    # 本地 BGE（ONNX）：data/models/bge-small-zh-v1.5/{model.onnx,tokenizer.json}
    local_embedding_dir: Path = PROJECT_ROOT / "data" / "models" / "bge-small-zh-v1.5"
    embedding_model: str = "embedding-3"
    embedding_dim: int = 512
    vector_backend: Literal["numpy", "qdrant"] = "numpy"
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_api_key: str | None = None
    qdrant_prefix: str = Field(default="deepsearch", pattern=r"^[a-zA-Z0-9_-]+$")
    qdrant_timeout: int = Field(default=4, ge=1)
    qdrant_exact: bool = True
    cross_encoder_dir: Path | None = None
    rerank_timeout_seconds: float = Field(default=3, gt=0)
    evidence_ttl_seconds: int = Field(default=86400, ge=60)
    rag_top_k: int = 5
    rag_candidate_k: int = 20
    # 混合检索两路权重：BM25 抓精确词面，dense 抓语义，权重可调用于消融
    rag_bm25_weight: float = 1.0
    rag_dense_weight: float = 1.0
    rag_enable_query_rewrite: bool = False
    rag_enable_evidence_followup: bool = False
    rag_preserve_coverage: bool = False
    rag_max_followups: int = Field(default=2, ge=0, le=2)
    rag_enable_llm_rerank: bool = False

    # ---- 搜索 ----
    # auto：有 TAVILY_API_KEY 用 tavily，否则 fixture；fixture 用于离线可复现演示
    search_backend: Literal["auto", "tavily", "fixture", "duckduckgo"] = "auto"
    fixture_dir: Path = PROJECT_ROOT / "data" / "fixtures" / "search"
    search_max_results: int = 5

    # ---- Agent / 版本开关 ----
    agent_version: Literal["v1", "v2", "v3"] = "v2"
    context_strategy: Literal["v1", "v2", "v3", "v4", "v5"] = "v2"
    memory_history_days: int = Field(default=90, ge=1, le=3650)
    memory_history_limit: int = Field(default=200, ge=1)
    memory_half_life_days: float = Field(default=14, gt=0)
    memory_dedup_cosine: float = Field(default=0.92, ge=0, le=1)
    memory_strategy: Literal["v1", "v2", "v3", "v4", "v5"] = "v2"
    prompt_version: Literal["v1", "v2", "v3"] = "v2"

    # ---- 上下文预算 ----
    max_tool_output_tokens: int = 1500
    context_soft_tokens: int = Field(default=8000, ge=1)
    research_max_calls: int = Field(default=12, ge=1)
    research_timeout_seconds: float = Field(default=120, gt=0)
    max_context_tokens: int = 30000
    context_output_reserve_tokens: int = Field(default=2048, ge=0)
    max_agent_steps: int = 30
    max_tool_calls: int = 20

    # ---- Agent 运行时 ----
    # langgraph：原生 StateGraph 实现（默认）；deepagents：旧封装，保留做对照
    agent_backend: Literal["langgraph", "deepagents"] = "langgraph"

    # ---- HITL：有副作用的工具执行前是否需要人工确认 ----
    enable_hitl: bool = True
    approval_required_tools: str = "generate_markdown,convert_md_to_pdf"

    # ---- 子智能体（子图）----
    # 子图挂 checkpointer 后，失败可以用同一个 thread_id 续跑，不重放已完成的工具
    subagent_checkpoint_enabled: bool = True
    subagent_max_attempts: int = 2
    subagent_recursion_limit: int = 25

    # ---- 持久化 / 观测 ----
    checkpoint_backend: Literal["memory", "sqlite"] = "sqlite"
    checkpoint_path: Path = PROJECT_ROOT / "data" / "checkpoints.db"
    memory_db_path: Path = PROJECT_ROOT / "data" / "memory.db"
    trace_dir: Path = PROJECT_ROOT / "data" / "traces"
    enable_trace: bool = True

    # ---- 服务 ----
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    upload_max_mb: int = 20
    allowed_upload_exts: str = ".pdf,.docx,.doc,.md,.txt,.xlsx,.xls,.csv,.json"

    # ---- 模型 ----
    # 原项目用 LLM_QWEN_MAX；这里兼容读取，避免改动旧 .env
    llm_model: str = Field(default="glm-4.7-flash", validation_alias="LLM_QWEN_MAX")
    llm_temperature: float = 0.2
    llm_timeout_seconds: int = 120
    llm_max_retries: int = 3

    @property
    def approval_required_set(self) -> set[str]:
        return {x.strip() for x in self.approval_required_tools.split(",") if x.strip()}

    @property
    def allowed_upload_ext_set(self) -> set[str]:
        return {x.strip().lower() for x in self.allowed_upload_exts.split(",") if x.strip()}

    def ensure_dirs(self) -> None:
        """创建运行期目录；脚本和 API 启动时调用。"""
        for path in (
            self.data_dir,
            self.output_dir,
            self.updated_dir,
            self.rag_index_dir,
            self.trace_dir,
            self.fixture_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """单例配置。评测脚本可以通过 `get_settings.cache_clear()` 重新加载。"""
    settings = Settings()
    settings.ensure_dirs()
    return settings
