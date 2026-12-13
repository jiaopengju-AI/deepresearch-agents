# DeepSearch · 多智能体研究助手

把一个研究问题拆成可执行的检索与分析任务，汇总网页、业务库和本地文档中的证据，经人工审批后导出 Markdown 或 PDF 报告。

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-multi--agent-1C3C3C)
![FastAPI](https://img.shields.io/badge/FastAPI-WebSocket-009688?logo=fastapi&logoColor=white)

[研究流程](#研究流程) · [评测结果](#评测结果) · [快速开始](#快速开始) · [任务队列](#任务队列) · [来源与许可](#来源与许可)

**本仓库的工程改造**围绕三个问题展开：如何找齐多份证据，如何在长对话中保留关键事实，以及如何让已接收的任务经受 API 进程重启。基于 [上游项目](https://github.com/didilili/deepsearch-agents) 二次开发。

| 验证场景 | 实验结果 | 复现材料 |
| :-- | :-- | :-- |
| 真实报告检索 · 120 题 | 前五条找齐全部证据 **85 → 95 题**，比纯关键词检索多 10 题 | [混合检索对照](evals/expanded/README.md) |
| 长任务续跑 · 80 条留出案例 | 450 token 档，模型输入中证据齐备 **57 → 80 条**（离线对照） | [上下文逐项对照](evals/expanded/context_continuation.md) |
| API 异常退出 · 单机故障注入 | Redis 与 Worker 保持运行，已接收的 **96/96 个模拟任务**全部完成 | [队列与恢复测试](evals/expanded/queue_bench.md) |

![DeepSearch 数据库分析与报告示例](docs/images/deepsearch-database-report-result.jpg)

<details>
<summary>查看更多界面 · 任务首页与网络检索</summary>

![任务首页](docs/images/deepsearch-agent-home.jpg)
![网络检索](docs/images/deepsearch-network-search-result.jpg)

</details>

## 研究流程

> 示例任务：结合本地行业报告和业务库的销售数据，分析电商业务表现。区分行业趋势与本店数据，标注来源后导出报告。

```mermaid
flowchart LR
    U[研究目标] --> S[LangGraph 主管]
    S --> T[按需调用专家]
    T --> W[网络搜索]
    T --> D[只读 SQL]
    T --> K[本地知识库]
    W & D & K --> E[汇总证据]
    E -->|需要补充| S
    E -->|准备导出| A{人工审批}
    A -->|批准| F[Markdown / PDF]
```

1. **分派任务**。[主管图](app/agent/graph/supervisor.py) 选择工具，[专家子图](app/agent/graph/subagents.py) 分别处理搜索、数据库与知识库请求。数据库查询通过 [SQL 守卫](app/tools/db/) 检查只读范围与允许访问的表。
2. **定位证据**。[本地 RAG](app/rag/) 解析 PDF、DOCX 和 Markdown，保留文档与页码。BM25 匹配专名，向量检索捕捉近义表达，RRF 按名次合并候选，再按配置重排。报告中的市场趋势与数据库统计结果可以分别核对。
3. **保留关键事实**。[上下文策略](app/agent/context/) 决定本轮模型能看到哪些工具结果。[跨任务记忆](app/agent/memory/) 单独处理长期偏好与历史事实，避免把“仅本次按周汇总”沿用到下一次任务。
4. **审批与续跑**。写文件前保存检查点，等待用户决定。前端通过 WebSocket 接收进度，启用 Redis 后可按事件游标补取近期消息。

[系统架构图](docs/images/deepsearch-system-architecture.svg) · [API 入口](app/api/server.py) · [执行轨迹](app/observability/)

## 评测结果

### 单轮检索 · 关键词和向量怎样互补

5 份真实报告共切出 362 个文本块。对同一批 120 道题，前五条结果包含任一标注页算“命中”，包含所有必需页才算“找齐”。

| 检索方法 | 命中题数 | 找齐题数 | 平均证据覆盖率 |
| :-- | --: | --: | --: |
| BM25 关键词 | 111/120 | 85/120 | 81.7% |
| BGE 向量 | 107/120 | 82/120 | 78.8% |
| RRF 等权融合 | **115/120** | **95/120** | **87.5%** |

等权融合比 BM25 多找齐 **10 题**，其中跨文档题从 5/20 提升到 9/20。[七组配置对照](evals/expanded/README.md)

### 多跳检索 · 什么时候值得再查一次

有些问题必须先读到附件编号，才能查到第二份材料。参考 PAR²-RAG，我们在 120 道合成挑战题上用离线规则控制器验证补搜策略。下表统计其中 99 道可答题的证据找齐情况，依赖双跳题是其中的 40 道。

| 检索策略 | 可答题找齐 | 依赖双跳找齐 | 平均检索次数 |
| :-- | --: | --: | --: |
| 单轮混合 | 59/99 | 0/40 | 1.00 |
| 根据证据迭代 | **96/99** | 37/40 | 1.51 |
| 覆盖扩展后再迭代 | 86/99 | **38/40** | 2.67 |

按证据迭代平均多查 0.51 次，补齐了 37 道双跳题。[挑战集与消融](evals/expanded/par2_expanded.md)

在另一组统一控制器对照中，真实报告题以单轮混合检索表现最好，找齐 **98/120**。因此 [检索管线](app/rag/pipeline.py) 保留单轮默认路径，按需开启 `RAG_ENABLE_EVIDENCE_FOLLOWUP=true`。两组实验配置不同，分数分别与组内基线比较。[跨语料对照](evals/expanded/par2_full.md)

### 上下文续跑 · 预算相同时能保留多少证据

固定输入上限为 450 token，在 80 条留出案例上比较模型输入。40 条报告题检查标注页是否可见，40 条合成题检查必需原句。v2、v3 使用离线抽取程序替代摘要模型。

| 上下文策略 | 证据齐备 | 报告页齐备 | 平均输入 token |
| :-- | --: | --: | --: |
| v2 摘要 | 57/80 | 40/40 | 404.6 |
| v3 分层 | 57/80 | 40/40 | 327.8 |
| [v4 按需回读](app/agent/context/strategies/v4_evidence.py) | **80/80** | 40/40 | **258.4** |

回读按关键词和业务编号找回原句，多保住的 23 条证据均来自合成案例。这里衡量输入中可见的证据，最终回答另行评估。[续跑评测](evals/expanded/context_continuation.md)

![450 token 下的证据齐备与平均输入量](evals/expanded/context_continuation_comparison.png)

### 跨任务记忆 · 兼顾精确编号和自然语言

[记忆 v4](app/agent/memory/strategies/v4_semantic.py) 在问题含明确业务编号时精确匹配，其他问题走 BGE 语义检索。下表展示同题复测的总通过数和三个代表性子集。

| 读取方式 | 全部确认题 | 仅给编号 | 自然改写 | 相邻业务缺证据 |
| :-- | --: | --: | --: | --: |
| v3 词面 | 101/120 | 20/20 | 9/20 | 2/10 |
| 纯 BGE | 100/120 | 4/20 | 16/20 | 10/10 |
| 双路合并 | 108/120 | 20/20 | 16/20 | 2/10 |
| v4 编号分流 | **116/120** | **20/20** | **16/20** | **10/10** |

[记忆分流复测](evals/expanded/README.md#v4-编号分流复测) · [端到端评测入口](evals/expanded/README.md)

## 快速开始

使用 Python 3.12、[uv](https://docs.astral.sh/uv/) 与 Node.js。在仓库根目录执行。首次运行使用 SQLite、示例文档与 hash 向量，完整研究任务需配置模型密钥。

```bash
uv sync
cp .env.example .env
# 在 .env 填写 OPENAI_API_KEY，并确认模型服务地址
uv run python scripts/init_local_db.py
uv run python -m app.rag.ingest --source docs/knowledge_base/sample --index data/index --version v2 --embedding hash
uv run python scripts/preflight.py --skip-llm
uv run uvicorn app.api.server:app --host 127.0.0.1 --port 8000
```

另开终端启动前端：

```bash
cd frontend
npm install
npm run dev
```

打开 [前端](http://localhost:5173) 或检查 [API 健康状态](http://127.0.0.1:8000/api/health)。Windows 也可使用 [启动脚本](scripts/dev.ps1)。

**切换实验配置** · [.env.example](.env.example) 采用上下文 v2、记忆 v3。可分别设置 `CONTEXT_STRATEGY=v4`、`MEMORY_STRATEGY=v4`。语义记忆需要本地 BGE 模型。检索评测另需对应语料与 BGE 索引，示例文档和 hash 向量仅用于跑通流程。

## 任务队列

默认 `TASK_BACKEND=local`。切换 Redis Streams 后，API 负责接收任务，Worker 独立执行，SQLite 保存图状态。单机多进程共享检查点、上传目录与输出目录。

- **提交** · `POST /api/task` 返回 `thread_id` 和 `job_id`。Lua 脚本原子检查会话占用、容量与提交频率。同一会话忙时返回 409，超过限额返回 429。
- **审批** · 等待人工确认时释放 Worker。审批通过后使用同一任务编号与检查点继续，WebSocket 重连时按游标补发近期事件。
- **恢复** · 未确认消息空闲 60 秒后可由其他 Worker 接管。尚未开始的任务继续执行，已开始且结果未知的任务标记为 `interrupted`，交由人工核对外部写入。

单机模拟 50 毫秒模型调用，同时将 Worker 数与模型并发名额从 2 调到 8，Redis 组完成吞吐由 **36.52 提升至 144.48 个任务/秒**。该测试衡量调度能力，真实研究任务的耗时还受模型和外部工具影响。

[任务队列源码](app/api/task_queue.py) · [Worker](app/api/worker.py) · [故障注入与扩容实验](evals/expanded/queue_bench.md)

<details>
<summary>启用 Redis 并运行故障回归</summary>

使用独立的 Redis 6.2+ 单实例，演示环境仅绑定本机。

```powershell
docker run -d --name deepsearch-queue -p 127.0.0.1:6379:6379 -v deepsearch-queue-data:/data redis:7-alpine redis-server --appendonly yes
```

在项目根目录的 .env 设置 TASK_BACKEND=redis、REDIS_URL=redis://127.0.0.1:6379/0 和 CHECKPOINT_BACKEND=sqlite。先启动一个 Worker，等 SQLite 初始化后再开第二个终端启动 API。可再启动多个 Worker，每进程同时执行一个研究任务。

```powershell
uv run python -m app.api.worker
# 另一终端
uv run uvicorn app.api.server:app --host 127.0.0.1 --port 8000
```

默认最多容纳 64 个排队与执行中的任务，主管和专家共享 4 个模型并发名额。可通过 `TASK_CAPACITY` 和 `TASK_MODEL_CONCURRENCY` 调整。

```powershell
$env:TEST_REDIS_URL="redis://127.0.0.1:6379/0"
uv run python -m pytest -q tests/test_redis_queue.py
```

</details>

## 本地验证

```bash
# 查看固定的 26 个端到端场景及来源
uv run python -m evals.expanded.e2e_cases
# 上下文与记忆的本地回归
uv run python evals/expanded/context_eval.py
uv run python evals/expanded/memory_eval.py
uv run python evals/expanded/memory_scope.py
```

[评测准备与复现命令](evals/expanded/README.md) · [测试目录](tests/) · [配置定义](app/config.py)

## 来源与许可

- 上游教程：<https://github.com/didilili/ai-agents-from-zero>
- 上游项目：<https://github.com/didilili/deepsearch-agents>
- 上游未声明许可证，本仓库用于个人学习与作品展示。详见 [NOTICE](NOTICE)。
