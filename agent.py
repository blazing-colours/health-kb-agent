
import os
import json
from dotenv import load_dotenv
from langchain.agents import create_agent 
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from rag import REFUSE_TEXT,build_context,retrieve
from rag import llm as judge_llm     # ← 必须起别名?
from prompts import SYSTEM_AGENT,CAN_ANSWER_TEMPLATE

load_dotenv()

llm = ChatOpenAI(
    model=os.getenv("deepseek_model"),
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
    temperature=0.3,
    request_timeout=30
)

@tool(response_format="content_and_artifact")
def search_health_kb(query: str) -> tuple[str, dict]:
    """
    当用户询问关于健康、疾病、症状、用药、日常护理等相关问题时，从企业健康知识库中检索资料。
    不适用于寒暄、闲聊、与健康无关的问题
    """
    hits = retrieve(query, k=5)
    if not hits:
        return REFUSE_TEXT, {"hits": [], "judge_calls": 0}   # ← 没到 judge，记 0

    context = build_context(hits)

    slim = [
        {"source": h["source"], "heading": h["heading"], "rerank": h["rerank"]}
        for h in hits
    ]

    raw = judge_llm.chat([
        {"role": "system", "content": CAN_ANSWER_TEMPLATE},
        {"role": "user", "content": f"【问题】\n{query}\n\n【资料】\n{context}"},
    ], json_mode=True)

    payload = {"hits": slim, "judge_calls": 1}

    if not json.loads(raw)["can_answer"]:
        return REFUSE_TEXT, payload

    return context, payload






agent = create_agent(llm, tools=[search_health_kb], system_prompt=SYSTEM_AGENT)


def show(result):
    for m in result["messages"]:
        print("=" * 60)
        print(type(m).__name__)
        for tc in (getattr(m, "tool_calls", None) or []):
            print("  ↳ 工具:", tc["name"], "| 参数:", tc["args"])
        print(m.content)
    print("=" * 60)
    n = sum(len(getattr(m, "tool_calls", None) or []) for m in result["messages"])
    ai = sum(1 for m in result["messages"] if type(m).__name__ == "AIMessage")
    print(f"→ 工具 {n} 次 | LLM {ai} 次")

def answer_agent(question: str) -> tuple[str, dict]:
    r = agent.invoke({"messages": [{"role": "user", "content": question}]})
    msgs = r["messages"]

    reply = msgs[-1].content
    queries, sources, judge_calls = [], [], 0
    for m in msgs:
        for tc in (getattr(m, "tool_calls", None) or []):
            queries.append(tc["args"].get("query", ""))
        art = getattr(m, "artifact", None) or {}
        sources.extend(art.get("hits", []))
        judge_calls += art.get("judge_calls", 0)
    seen, uniq = set(), []
    for s in sources:
        key = (s["source"], s["heading"])
        if key not in seen:
            seen.add(key)
            uniq.append(s)

    tool_msgs = [m for m in msgs if type(m).__name__ == "ToolMessage"]
    refused = any(str(m.content).startswith(REFUSE_TEXT) for m in tool_msgs)

    ai = sum(1 for m in msgs if type(m).__name__ == "AIMessage")
    return reply, {
        "queries": queries,
        "sources": uniq,
        "refused": refused,
        "llm_calls": ai,
        "tool_calls": len(queries),
        "judge_calls": judge_calls,      # ← 这里
    }



if __name__ == "__main__":
    for _ in range(5):
        r = agent.invoke({"messages":[{"role":"user","content":"布洛芬怎么吃"}]})
        n = sum(len(getattr(m, "tool_calls", None) or []) for m in r["messages"])
        ai = sum(1 for m in r["messages"] if type(m).__name__ == "AIMessage")
        print(f"工具 {n} 次 | LLM {ai} 次")
