# health-kb-agent · 企业健康知识库 AI 助手

面向"AI 应用工程师"岗位的实战项目。目标不是做个玩具，而是**跑通一条从数据到上线、可评测、可讲清的完整链路**。

## 这个项目要覆盖的能力

| JD 能力块 | 本项目对应实现 | 状态 |
|---|---|---|
| ① AI 应用开发 | provider 抽象层 + Prompt 模板 + 结构化输出 | 进行中 |
| ② Agent 与工具调用 | LangGraph + 3 个 Function Calling 工具 | 待做 |
| ③ RAG 与知识库 | 混合检索 + Rerank + 引用溯源 | 待做 |
| ④ 效果优化与评测 | 测试集 + 自动化评测 + 幻觉治理 | 待做 |
| ⑤ AI 工程化 | 重试/降级/超时 + 日志 + Token 成本报表 | 待做 |

## 技术栈

- Python 3.13 · venv
- 模型：DeepSeek API（OpenAI 兼容）＋ provider 抽象层
- 编排：LangChain / LangGraph
- 检索：Chroma + 本地 BGE embedding + bge-reranker
- 服务：FastAPI（SSE 流式）＋ Streamlit
- 评测：自研脚本 + LLM-as-judge

## 目录结构

```
health-kb-agent/
├── day0_hello_llm.py     # D0：流式 / 结构化输出 / token 用量
├── .env.example          # 复制为 .env 并填 key
├── .venv/                # 虚拟环境（已建好）
└── README.md
```

## 运行

```bash
# 1. 准备 key
cp .env.example .env        # 然后编辑 .env 填入 DEEPSEEK_API_KEY

# 2. 跑 D0
.venv/Scripts/python.exe day0_hello_llm.py
```

## 进度记录

- [x] **D0** 环境与地基：venv、依赖、流式输出、JSON 输出、token 用量
- [ ] D1 模型调用层 + Prompt 工程
- [ ] D2 RAG 数据管道
- [ ] D3 RAG 检索与生成
- [ ] D4 Agent 与工具调用
- [ ] D5 评测与工程化
- [ ] D6 产品化与上线
- [ ] D7 项目包装与面试弹药

## 关键指标（随项目推进刷新，面试就靠它）

| 指标 | 当前 | 目标 |
|---|---|---|
| 检索召回率 Recall@5 | — | ≥ 85% |
| 答案忠实度 | — | ≥ 90% |
| P95 延迟 | — | < 2s |
| 单次问答成本 | — | < 0.01 元 |
