# DeepResearch Agent

> LangGraph 多智能体深度研究 · 本地 RAG · 上下文/记忆策略 · 可评测

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-multi--agent-1C3C3C)
![FastAPI](https://img.shields.io/badge/FastAPI-WebSocket-009688?logo=fastapi&logoColor=white)

![DeepResearch 首页](docs/images/deepsearch-agent-home.jpg)

基于 [didilili/ai-agents-from-zero](https://github.com/didilili/ai-agents-from-zero) 实战项目与配套仓库 [deepsearch-agents](https://github.com/didilili/deepsearch-agents) 二次开发。原始版权归原作者；本仓库的工程化改造、评测与文档由我完成。来源与许可见 [NOTICE](NOTICE)。

## 项目简介

面向复杂研究任务的多智能体系统。用户给出研究目标，系统会规划任务，分派网络搜索、数据库查询、本地知识库检索和文件读取等子任务，汇总证据后生成回答、Markdown 或 PDF。后端使用 FastAPI + WebSocket，编排使用 LangGraph supervisor + 专家子图。

## 核心能力

- **多智能体编排**：`supervisor ↔ tools` 主图 + 网络/数据库/知识库专家子图；写文件前 HITL 审批；子图独立 checkpoint 续跑。
- **本地 RAG**：PDF/DOCX/Markdown 解析、结构感知/父子切片、BM25 + embedding、RRF、rerank、引用。
- **上下文工程**：截断、LLM 摘要、分层上下文，以及 LangGraph 可选的原始证据回读。
- **记忆管理**：会话缓冲 / episodic 摘要 / 词面长期记忆 / 向量长期记忆。
- **工具与安全**：SQL Guard（AST、只读、表白名单、自动 LIMIT）、Tavily/fixture 搜索降级。
- **可观测与评测**：JSONL trace；检索、上下文、记忆 runner 与数据集。
- **工程化**：SQLite checkpoint、FastAPI/WebSocket、React 前端、Docker/MySQL 可选。

## 我的工作

| 模块 | 内容 | 入口 |
|---|---|---|
| Agent 编排 | 从 DeepAgents 切换为 LangGraph 原生 `supervisor ↔ tools` 主图 + 专家子图；保留 DeepAgents 作为对照后端 | `app/agent/graph/` |
| 本地 RAG | PDF/DOCX/Markdown 解析、结构感知/父子切片、BM25 + embedding、RRF、rerank、引用 | `app/rag/` |
| 上下文工程 | 截断、摘要、分层、按需证据回读 | `app/agent/context/` |
| 记忆 | v1 会话缓冲 / v2 任务摘要 / v3 词面长期记忆 / v4 向量长期记忆 | `app/agent/memory/` |
| Prompt | 结构化主/子智能体提示词、证据表、失败策略 | `app/prompts/` |
| SQL 安全 | sqlglot AST 校验、只读、表白名单、自动 LIMIT、超时 | `app/tools/db/` |
| 搜索降级 | Tavily + fixture provider，离线可演示 | `app/tools/search/` |
| 可观测与评测 | JSONL trace；检索 / 上下文 / 记忆 runner 与数据集 | `app/observability/`、`evals/` |

## 架构

![系统架构](docs/images/deepsearch-system-architecture.svg)

```text
浏览器 (Vite)
  -> FastAPI / WebSocket
     -> LangGraph supervisor
        ├─ 网络搜索子图 (Tavily / fixture)
        ├─ 数据库子图 (SQLite / MySQL + SQL Guard)
        ├─ 知识库子图 (本地 RAG / 可选 RAGFlow)
        └─ 文件子图 (Markdown / PDF)
     -> SQLite checkpoint / memory / JSONL trace
     -> evals (检索、上下文、记忆)
```

## 快速开始

环境：Python 3.12、[uv](https://docs.astral.sh/uv/)、Node.js。

```bash
# 1. 后端依赖
uv sync
# 如果 uv.lock 与本地环境不一致：
# uv pip install -r requirements.txt

# 2. 配置
cp .env.example .env
# 至少填写 OPENAI_API_KEY；默认 EMBEDDING_BACKEND=hash，可离线跑

# 3. 初始化 SQLite 业务库
uv run python scripts/init_local_db.py --force

# 4. 构建本地 RAG 索引（示例语料在 docs/knowledge_base/sample/）
uv run python -m app.rag.ingest --source docs/knowledge_base --index data/index --version v2 --embedding hash

# 5. 预检 + 冒烟
uv run python scripts/preflight.py --skip-llm
uv run python scripts/smoke_test.py

# 6. 启动后端
uv run uvicorn app.api.server:app --host 127.0.0.1 --port 8000

# 7. 启动前端（另开终端）
cd frontend
npm install
npm run dev
```

Windows 一键启动：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/dev.ps1
```

访问：

- 前端：<http://localhost:5173>
- 健康检查：<http://127.0.0.1:8000/api/health>
- 记忆：<http://127.0.0.1:8000/api/memory?user_id=default_user>

### Redis 长任务队列（可选）

默认 TASK_BACKEND=local。单机多进程演示使用 Redis 6.2+ 单实例、相同的 SQLite 检查点、上传目录和输出目录。先按上面的步骤安装依赖和配置模型。可以在本机用 Docker 启动一个独立 Redis。

```powershell
docker run -d --name deepsearch-queue -p 127.0.0.1:6379:6379 -v deepsearch-queue-data:/data redis:7-alpine redis-server --appendonly yes
```

在项目根目录的 .env 设置 TASK_BACKEND=redis、REDIS_URL=redis://127.0.0.1:6379/0 和 CHECKPOINT_BACKEND=sqlite。先启动一个 Worker，等 SQLite 初始化后再开第二个终端启动 API。可再启动多个 Worker，每进程同时执行一个研究任务。

```powershell
uv run python -m app.api.worker
# 另一终端
uv run uvicorn app.api.server:app --host 127.0.0.1 --port 8000
```

**执行链路**　POST /api/task 返回 queued、thread_id 和 job_id。GET /api/task/{thread_id} 查看该会话最新任务。Redis Lua 脚本原子判断会话占用、容量和提交限额，再将任务写入 Stream。相同会话执行中或待审批时再次提交会收到 409。容量或频率超限返回 429。健康接口的 outstanding_jobs 统计排队及执行中的任务。

- TASK_CAPACITY 默认 64。TASK_SUBMISSIONS_PER_MINUTE 默认 0，可设为 10 演示从首次提交起计时的 60 秒固定窗口。按请求中的 user_id 计数，前端省略该字段时共享 default_user。此标识仅用于演示，未接入用户认证。
- TASK_MODEL_CONCURRENCY 默认 4。主管和专家在调用模型前共享 Redis 有序集合中的名额，调用结束即释放。单次等待和执行各有 600 秒上限，异常退出后名额最长保留 630 秒。所有 Worker 使用相同配置。限额覆盖 LangGraph 主管和专家的异步模型调用。
- Worker 在等待人工审批时保存状态并确认本次消息。POST /api/task/{thread_id}/approve 提交审批后沿用原 job_id 和会话检查点。取消接口支持排队和运行中的任务。WebSocket 自动重连携带 after 游标，补发最近约 512 条事件范围内的缺失记录。事件可能含报告、记忆和工具参数，演示环境仅绑定本机。
- 未确认消息空闲 60 秒后可由空闲 Worker 接管。尚未开始的消息继续执行。已开始但结果未知时标记 interrupted，人工核对产物。过期 Worker 无法再向该消息提交结果，文件写入等外部动作仍需独立核对。任务终态和待审批状态默认保留 24 小时。

**复现实验**　在独立 Redis 上运行以下命令。测试使用随机命名空间，按测试前缀清理。模型使用固定回复，压测任务用 20 毫秒异步等待模拟执行。双进程用例预先入队 100 个不同会话，两个进程各消费 50 个，按会话计数并检查最终状态。该用例验证任务分配和处理次数，线上吞吐及真实模型回答质量需另测。

```powershell
$env:TEST_REDIS_URL="redis://127.0.0.1:6379/0"
uv run python -m pytest -q tests/test_redis_queue.py
```

[Redis 并发压测与故障回归](evals/expanded/queue_bench.md)覆盖 10、50、100、200 个突发请求。单机模拟 50 毫秒模型调用时，200 个请求在容量 256 下全部完成，Redis 版完成吞吐为 36.36 个/秒，进程内为 38.67 个/秒。默认容量 64 下每轮接收并完成 74 个，其余 126 个返回 429，未完成任务峰值为 64。

[扩容与 API 重启对照](evals/expanded/queue_bench.md)中，已接收的 96 个模拟任务在 API 进程异常退出后，进程内模式保留 0 个，Redis 与 Worker 存活时保留并完成 96 个。两组同时增加执行名额均能提高吞吐，Redis 组从 2 个 Worker 的 36.52 个/秒升至 8 个 Worker 的 144.48 个/秒，模型并发额度同步增加。

## 评测

### 扩充评测结果

检索、上下文和记忆各有 **120 个案例**。以下为本地开发回归结果。

| 套件 | 对照结果 |
| --- | --- |
| 检索 | 同一批题跑七组配置。BM25 前五找齐 **85/120**，BM25 + 向量等权融合找齐 **95/120**（+8.3 个百分点），其中跨文档题找齐从 **5/20** 提升到 **9/20**。|
| 上下文 | 900 token 预算下，修订值、来源和范围三项齐备的案例数为 **截断 50/120、摘要 110/120、分层 100/120**。摘要和分层使用离线抽取夹具。|
| 记忆 | 预置候选下，长期记忆策略通过 **20/20** 次更新和 **10/10** 次撤回。作用域修复将临时要求误注入长期默认从 **13/13 降至 0/13**，显式历史召回维持 **13/13**。|
| 回归 | 编排用例 **6/6** 通过，pytest **37/37** 通过。|

“找齐”要求前五个检索结果覆盖题目所需的全部标注证据。查询改写使用规则夹具，真实生成模型的改写、摘要和记忆抽取效果待测。[完整对照表与复现命令](evals/expanded/README.md)

记忆 v4 以 `MEMORY_STRATEGY=v4` 启用。明确业务编号走精确匹配，其余问题走本地 BGE。在 120 道确认题的同题复测中，v4 通过 **116/120**，其中仅给编号 **20/20**、自然改写 **16/20**、相邻业务缺证据 **10/10**。[扩评对照与复现](evals/expanded/README.md#v4-编号分流复测)

### PAR2-RAG 检索实验

参考 ACL 2026 Industry Track 的 PAR²-RAG，将覆盖扩展与证据驱动补搜分开做消融。实验使用 **120 道合成挑战题**，其中 99 道可答，40 道的第二跳依赖第一跳获得的附件编号。[论文](https://aclanthology.org/2026.acl-industry.118/)

| 方法 | 整体找齐 /99 | 依赖双跳 /40 | 并行比较 /19 | 平均检索次数 |
| --- | ---: | ---: | ---: | ---: |
| 单轮混合 | 59 | 0 | 19 | 1.00 |
| 仅覆盖扩展 | 48 | 0 | 8 | 2.16 |
| 仅根据证据迭代 | **96** | 37 | **19** | 1.51 |
| 两阶段组合 | 86 | **38** | 8 | 2.67 |

找齐要求前五覆盖全部金标证据。两阶段比仅迭代多找齐 1 道双跳题，但少找齐 11 道并行比较题。实验运行本地 BM25、BGE 与 RRF，规划和证据判断使用确定性控制器。真实 LLM 与真实报告的端到端收益待测。[结果、消融口径与复现命令](evals/expanded/par2_expanded.md)

同一个通用离线控制器在全量 120 道真实报告题上，单轮、仅覆盖扩展、仅迭代、两阶段分别找齐 **98/120、93/120、95/120、91/120**。真实报告当前以单轮为基线。两套语料的同控制器对照、分题型结果与复现方式见 [全量检索对照](evals/expanded/par2_full.md)。

### 上下文续跑实验

按需回读的设计来自 2026 年 11 月 SCH 预印本。评测通过 ICML 2026 的 ACON 所采用的失败对照思路，追踪证据从原始轨迹到压缩后模型输入的去向。实验同时加入 Observation Masking 作为低成本基线。[SCH](https://arxiv.org/abs/2611.24357) · [ACON，ICML 2026](https://proceedings.mlr.press/v306/kang26b.html) · [Observation Masking](https://kairos.jetbrains.com/research/articles/the-complexity-trap)

新增续跑评测包括 80 条合成轨迹和 40 条由真实报告检索题改造的续跑案例，按组分为 40 条开发、80 条留出。[120 条问句、分组与金标](evals/expanded/context_continuation_cases.jsonl)

![450 token 档证据齐备与平均输入量对照](evals/expanded/context_continuation_comparison.png)

450 token 档 v4 找齐 **80/80**，v2、v3 均为 **57/80**。多出的 23 题来自工具裁剪、主子 Agent 交接和版本冲突，真实报告页覆盖持平。v2、v3 使用离线抽取夹具，指标衡量必需证据在模型输入中是否可见。[论文与实现对应关系、分题型结果、原文位置对照](evals/expanded/context_continuation.md)

### 基础评测命令

```bash
# 检索：v1 / v2 / v3
uv run python -m evals.runners.run_retrieval --version v1 --k 5 --index data/index
uv run python -m evals.runners.run_retrieval --version v2 --k 5 --index data/index

# 上下文
uv run python -m evals.runners.run_context --limit 2

# 记忆
uv run python -m evals.runners.run_memory --mode rule
uv run python -m evals.runners.run_memory --mode llm --limit 2
```

结果写入 `evals/results/`（不提交），人读报告在 `evals/reports/`。

## 目录结构

```text
app/
  agent/
    graph/          # LangGraph supervisor + 专家子图
    context/        # 上下文策略
    memory/         # 记忆 v1 至 v4
    orchestration/  # 并行、预算
    subagents/      # 网络 / 数据库 / 知识库子智能体
  rag/              # 解析、切片、embedding、索引、检索、rerank
  tools/
    db/             # SQL Guard 与 SQLite/MySQL 后端
    search/         # Tavily / fixture
  observability/    # JSONL trace
evals/              # 数据集、指标、runner、报告
tests/              # 单元 + 集成测试
scripts/            # 初始化、预检、冒烟、启动
frontend/           # React + Vite
docs/knowledge_base # 示例语料（可替换为自己的 PDF/Markdown）
```

## 设计说明

- 默认 `EMBEDDING_BACKEND=hash`，零依赖启动；有 embedding 额度时切换 `zhipu` 获得语义检索。
- RAGFlow、Docker、MySQL 都是可选后端；默认本地 SQLite + 本地索引。
- `docs/knowledge_base/sample/` 提供自写示例语料，可直接替换为自己的 PDF/Markdown。

## 来源与许可

- 上游教程：<https://github.com/didilili/ai-agents-from-zero>
- 上游项目：<https://github.com/didilili/deepsearch-agents>
- 来源、版权与许可见 [NOTICE](NOTICE)。
