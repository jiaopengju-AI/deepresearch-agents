# DeepSearch · 多智能体研究助手

从一个研究问题出发，查阅行业报告、网络资料和业务数据，生成带来源的研究报告。支持长任务续跑、跨会话记忆和报告导出审批。

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-1C3C3C)
![FastAPI](https://img.shields.io/badge/FastAPI-WebSocket-009688?logo=fastapi&logoColor=white)

[应用场景](#应用场景) · [模型测试](#模型测试) · [更多界面](#更多界面) · [来源与许可](#来源与许可)

![DeepSearch 业务数据分析与报告](docs/images/deepsearch-database-report-result.jpg)

## 应用场景

> 对比行业报告与店铺销售数据，说明哪些趋势也出现在本店，列出依据并导出报告。

- **多来源研究**　把行业观点和店铺经营数据放在一起比较，保留文档页码，方便核对结论。
- **连续追问**　研究中途可以追问某个数字的出处，或要求按最新修订的口径重新分析。
- **跨任务记忆**　支持沿用长期偏好，也能将“这次只看华东地区”限定在当前任务。
- **长任务管理**　支持查看进度、断线重连和任务取消。写入报告前由用户审批，可导出 Markdown 或 PDF。

## 模型测试

在仓库根目录的 `.env` 中配置 OpenAI 兼容服务的 `OPENAI_BASE_URL`、`OPENAI_API_KEY` 和模型名 `LLM_QWEN_MAX`。请勿提交密钥。测试会将示例问题与相关上下文发送至指定服务，可能消耗额度。

```bash
uv sync
uv run python -m evals.live
```

单独测试时，在命令末尾添加 `--case` 和场景名。

| 场景 | 测试入口 |
| :-- | :-- |
| 报告检索与问答 | `--case retrieval` |
| 多跳检索与问答 | `--case multihop` |
| 长任务续跑与引用 | `--case context` |
| 跨任务记忆与偏好更新 | `--case memory` |

[查看测试入口](evals/live.py) · 默认运行全部场景，任一场景失败时返回非零退出码。

## 更多界面

![研究任务首页](docs/images/deepsearch-agent-home.jpg)
![网络资料研究结果](docs/images/deepsearch-network-search-result.jpg)

## 来源与许可

基于 [didilili/deepsearch-agents](https://github.com/didilili/deepsearch-agents) 与 [配套教程](https://github.com/didilili/ai-agents-from-zero) 二次开发。本仓库的改进涵盖研究任务编排、证据检索、上下文管理、长期记忆与任务恢复。

上游未声明许可证。本仓库用于个人学习与作品展示，版权与使用说明见 [NOTICE](NOTICE)。
