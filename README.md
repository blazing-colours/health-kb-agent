# 企业健康知识库 AI 助手

公司内部的健康资料是 9 份 Markdown（感冒流感、儿童发热、用药禁忌、高血压、糖尿病、急救等）。员工想问一句"成人布洛芬一天最多吃几次"，得翻半天文档，翻到了也不确定是不是最新的。

这个项目把这些文档做成可问答的知识库：**答案必须带出处，资料里没有的直接回"资料中未提及"，不编。**

`Python 3.13` · `FastAPI` · `LangChain / LangGraph` · `Chroma` · `bge-small-zh` + `bge-reranker` · `DeepSeek / 智谱 GLM` · `Vue3`

---

## 它能做什么

- **网页提问，返回完整过程**：答案（每句带 `[编号]` 出处）+ 模型自己改写出的检索式 + 检索到的章节和重排分 + 本轮 LLM / 工具调用次数与耗时。
- **模型自己决定要不要检索**：寒暄类 0 次，用药类 1 次，复杂问题并行 2 次。
- **四种回答形态**：资料有明文 → 直答带出处；有可推算依据 → 摆依据 + 标"据资料推算"；前提不足 → 反问；无据 → 拒答。
- **两个端点**：`/ask` 走纯 RAG（手写链路），`/chat` 走 Agent（模型自主调工具）。两条链路并存，方便对比。

```jsonc
// POST /ask
{ "question": "感冒和流感有什么区别？", "k": 3 }

// 实际返回（2026-12-08 跑通，未删改）
{
  "answer": "普通感冒症状轻，以鼻塞、流涕、打喷嚏为主，发热少见；流感起病急，高热、头痛、全身酸痛、乏力明显 [1]。",
  "refused": false,
  "sources": [
    { "source": "101_感冒与流感的区别.md", "heading": "症状区别", "rerank": 0.9989 },
    { "source": "101_感冒与流感的区别.md", "heading": "病程",     "rerank": 0.5068 },
    { "source": "101_感冒与流感的区别.md", "heading": "处理建议", "rerank": 0.0273 }
  ],
  "latency_ms": 8797
}
```

`/chat` 在此基础上多返回四个字段：`queries`（模型改写出的检索式）、`llm_calls`、`tool_calls`、`judge_calls`。

> 上面这次 `latency_ms` 是 8797，因为当次 DeepSeek 的 key 失效、自动切到了备用模型。正常走主模型约 5 秒。

---

## 快速开始

```bash
# 1. 依赖（先单独装 CPU 版 torch，否则会拖进 CUDA 版，多 3GB）
pip install torch==2.14.1+cpu --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 2. 配置（需要 DeepSeek 和智谱两家 key，用于主备降级）
cp .env.example .env

# 3. 建库（首次会下载两个 bge 模型，约 400MB，走 hf-mirror）
python index.py

# 4. 起后端
uvicorn api:app --reload --port 8000
# 接口文档 http://127.0.0.1:8000/docs

# 5. 起前端
cd web && npm install && npm run dev
```

---

## 数据流

```mermaid
flowchart TD
    A["data/*.md<br/>9 篇资料"] --> B["chunker.py<br/>按 ## 标题切 36 块<br/>每块带 source / heading"]
    B --> C["bge-small-zh-v1.5<br/>512 维本地向量"]
    C --> D[("Chroma<br/>持久化到 .chroma")]

    Q["用户提问"] --> E["向量化"]
    D --> F["top-k 召回（k=5）"]
    E --> F
    F --> G["bge-reranker-base<br/>Cross-Encoder 重排"]
    G --> H{"rerank ≥ 0.1"}
    H -- 否 --> R["资料中未提及"]
    H -- 是 --> I["can_answer 判别<br/>JSON：能 / 不能 + 理由"]
    I -- 不能 --> R
    I -- 能 --> J["四档 Prompt 生成<br/>强制标 [编号] 出处"]
    J --> K["答案 + 出处"]
```

Agent 链路（`/chat`）把 `retrieve → can_answer → 拼上下文` 整段包成工具 `search_health_kb`，交给模型决定调不调、调几次。

---

## 五个实际做过取舍的地方

### 1. 检索阈值：试过 0.35，撤回到 0.1

当初想用一个分数同时解决"召回"和"能不能答"。13 题实测分布：C 类（库里没有的题）top1 最高 **0.3039**，A/B 类最低 **0.4102**——取 0.35 正好能把 C 类 4/4 拦在检索层。

但真实问法一测就破：**"布洛芬该怎么吃比较好，我胃不太好"被误拒了**。它是 A 类题，只是因为用户多说了一句"胃不太好"，分数掉到阈值以下。

**结论：相关性分数不能代替可答性判断。** 它会同时做两件错事——"够相关但没答案"放过去，"相关但表述绕"被拦下来。所以阈值退回 0.1 只做粗筛，能不能答交给下面那一层。

代码里这段决策直接写在 `rag.py` 的注释里。

### 2. 分数 0.155 的召回，内容跟问题完全无关

`can_answer` 这层是这么来的：一条 **0.155** 分的召回已经过了 0.1 门槛，但内容跟问题八竿子打不着。

这层做的事：拿「问题 + 检索到的资料」去问一个独立的判别模型，只要 JSON 两个字段 `{can_answer, reason}`。它的 system prompt 里写死了两句：

> 「主题相关」不等于「能回答」。资料讲同一类话题，但没提问题问的那件事 → no。
> 不许用你自己的医学常识去补资料里缺的部分。

**判 FALSE 不等于没检索。** 这是两件事，所以 `/chat` 的返回里 `tool_calls` 和 `judge_calls` 分开计：`retrieve` 返回空时 `tool_calls=1` 但 `judge_calls=0`（提前 return，没走到判别）。

### 3. 混合检索：实现了、测了，然后决定不做

本来打算上 BM25 + 向量做混合检索。做完对比实验后放弃：

- A 类（明文可答）向量已经 4/4 全中，加 BM25 是纯冗余；
- B 类（要推算）用词和资料 **完全不重合**，关键词检索救不了；
- C 类（库里没有）**零重合**，BM25 也帮不上；
- 药名题 `布洛芬用法用量` 重排分已经 **0.9489**，BM25 没救回任何东西。

反例倒是很清楚：虚词"了"能拿到 3.07 分；10 个药名里 5 个被 jieba 拆碎。

**为了"不做"这件事，我先付了实现和测试的成本，再拿数字决定不做。** 代码留在 `bm25_probe.py`，主链路没有引用它。

### 4. 端点用 `def`，不用 `async def`

内部全是同步阻塞：OpenAI SDK 同步调用、本地 CrossEncoder 推理。写成 `async def` 会卡住事件循环，并发反而更差。

`def` 端点 FastAPI 会自动丢进线程池。实测 **10 个并发请求全部返回 200，总墙钟 2.3–3.3s**（脚本 `stress_test.py`，可复跑）。

判断规则不是"看 async/def 写法"，是**看函数内部有没有 `await`**。没有就别写 async。

### 5. 切分按章节标题，不按固定长度

按 `\n## ` 切，每块带 `source` + `heading` 两级元数据。这样引用能精确到"第几篇 · 第几节"，用户可以直接翻原文核对。

代价是块长度不均（长的上千字），但换来了出处可验证——这是这个项目最重要的约束。

---

## AI 工具参与的部分

用 **Claude Code** 和 **Cursor** 承担主要编码量，参与的环节是：写实现代码、查框架文档、排查报错。

**不交给它们的：架构设计、技术选型、验收标准。** 这三样改错了没法回滚，所以都是先自己定下来，再让它们写。

选型全部靠实测数字定，不靠"哪个更流行"：

- 阈值从 0.35 撤回到 0.1 —— 依据是 13 题分数分布，加上真实问法被误拒；
- 混合检索不做 —— 先实现 BM25、测完四类题、拿数字否掉；
- 端点写 `def` 不写 `async def` —— 函数里没有 `await`，10 并发实测 10/10。

**验证 AI 输出的方式是可执行的，不是"看起来对"：**

| 它给的结论 | 我怎么验 | 结果 |
|---|---|---|
| "你的需求文档里定过：文档行数不得超过代码行数" | `grep` 全文 | 零命中，是它编的 |
| "文档里有 5 处结论已经过时" | 逐条 `grep` | 一半不存在 |
| "`with_fallbacks` 可以给 Agent 链路做降级" | 实际跑一遍 | 塞不进去，`model` 只收 `BaseChatModel` |
| "框架默认带了超时和降级" | 读函数签名 | `request_timeout` 默认 `None`（等于无限等），fallback 默认没有 |

前两条是幻觉，后两条是把"能配"说成了"已配"。**这两类错误都不报错，只会悄悄改变结论**——所以只能靠对代码和数字，靠读一遍是发现不了的。

---

## 实测

评测集在 `eval_set.py`，12 道题按"正确答案形态"分三类，A4 / B2 / C2 三条作为 hold-out，调 prompt 时不许看。

| 项目 | 结果 | 数据来源 |
|---|---|---|
| A 类（明文可答）召回 | 4 / 4 | `eval_results_v3.json` |
| B 类（需一步推算）召回 | 4 / 4 | 同上 |
| C 类（库里没有）召回 | 0 / 4（**这是对的结果**） | 同上 |
| C 类拒答 | 4 / 4 | 同上 |
| 回答判定通过 | 11 / 12 | `judged_results.json` |
| 忠实度（回答拆 claim 逐条查资料） | 14 / 15 题全部 claim 有依据 | `faithful_results.json` |
| 10 并发 | 10 / 10 返回 200，总墙钟 2.3–3.3s | `stress_test.py` |
| 模型降级 | 主模型 401 时自动切备用并正常返回 | 2026-12-08 实测（见下方） |

**没过的那两条，也写在这：**

- **B1「成人布洛芬一天最多吃几次」被拒答。** 资料给了每次 0.2–0.4 克、24 小时不超 1.2 克，能算出 3–6 次。模型没做这一步除法，直接说"资料中未提及"。这是我目前最想修的一条——它暴露的是"推算"这一档还不够稳。
- **FC1 出现 4 条无依据结论。** 这是压力测试里故意放的高仿真幻觉题，说明约束不是 100% 生效。

复跑方式：`python eval_run.py`（召回）、`python judge.py`（判定）、`python faithfulness.py`（忠实度）。

---

## 目录

| 文件 | 干什么 |
|---|---|
| `providers.py` | 模型厂商抽象：`LLMProvider` 基类 → DeepSeek / 智谱两个实现 → `LLMClient` 按顺序降级 |
| `prompts.py` | 全部 Prompt：V1（无约束）/ V2 / V3（四档规则）、judge、can_answer、faithfulness、agent |
| `chunker.py` | 按 `\n## ` 切块，输出 `{source, heading, text}` |
| `index.py` | 建库：切块 → 向量化 → 写入 Chroma |
| `rag.py` | 手写 RAG 主链路：`retrieve`（召回 + 重排 + 粗筛）、`build_context`、`answer` |
| `agent.py` | Agent 版：把检索包成 `search_health_kb` 工具，交给 `create_agent` 编排 |
| `api.py` | FastAPI 双端点 `/ask`、`/chat`，CORS，耗时统计 |
| `schemas.py` | Pydantic 契约（请求 / 响应 / 判别 / 忠实度） |
| `eval_set.py` | 12 道评测题 + 证据 |
| `eval_run.py` · `judge.py` · `faithfulness.py` | 三个评测脚本：召回 / 判定 / 忠实度 |
| `stress_test.py` · `concurrency_test.py` | 并发压测（10 并发 / 3 并发，带预测栏） |
| `bm25_probe.py` | BM25 对比实验（**主链路未引用**，只为决策留证据） |
| `day0_hello_llm.py` · `token_demo.py` · `lc_hello.py` · `ceshi.py` 等根目录零散脚本 | 早期单点实验（流式 / token / LangChain 最小例），**非主链路** |

---

## 已知限制

- **单轮**。每次请求独立，没有会话历史，也没有多轮记忆。
- **口语化提问召回不稳。** 问「布洛芬怎么吃」，召回来的是「用途」章节而不是「用法」——这句话里没有"用法"两个字，向量没抓住。同一句话换成「布洛芬用法用量」，命中的就是「用法」。**越具体越准，越口语越飘。**
- **`can_answer` 判的是模型改写后的 query**，不是用户原话。模型改写跑偏时，判别也会跟着偏。
- **出处编号 `[1][2]` 是跨请求不唯一的**，只在本轮内有效。
- **知识库只有 36 块**，扩容判据不是文档数，是"每个主题的切面数"——现在 6 个检索位装 36 块，同一主题必然重叠。
- **模型降级只在手写链路生效。** `create_agent` 的 `model` 参数收 `BaseChatModel`，`with_fallbacks` 塞不进去。实测验证过：主模型 key 失效时 `/ask` 自动切备用返回 200，`/chat` 直接 500。
- **前端只做了单页**，没有移动端适配，也没有历史记录列表。

---

## 技术栈

| 层 | 用的什么 | 备注 |
|---|---|---|
| 语言 | Python 3.13 | venv |
| 服务 | FastAPI + Uvicorn | `def` 端点 + 线程池 |
| 编排 | LangChain 1.4.7 / LangGraph 1.2.17 | Agent 用 `create_agent` |
| 向量库 | Chroma 1.5.9 | 本地持久化，单机 |
| Embedding | `BAAI/bge-small-zh-v1.5` | 512 维，CPU，本地 |
| 重排 | `BAAI/bge-reranker-base` | Cross-Encoder，CPU，本地 |
| 模型 | DeepSeek `deepseek-chat` + 智谱 `glm-4-flash` | 手写降级，超时 30s，重试 2 |
| 前端 | Vue 3 + TypeScript + Vite | 单页，展示检索过程 |
