#引入langchain进行agent封装等操作


import os

import prompts
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from rag import REFUSE_TEXT, build_context, retrieve      # 内核三个函数，原样复用

load_dotenv()                                              # ← 注意顺序：必须在下面 getenv 之前

PROVIDERS = [
    {
        "name": "DeepSeek",
        "model": os.getenv("deepseek_model"),
        "api_key": os.getenv("DEEPSEEK_API_KEY"),
        "base_url": "https://api.deepseek.com",
    },
    {
        "name": "Zhipu",
        "model": os.getenv("zhipu_model"),
        "api_key": os.getenv("ZHIPU_API_KEY"),
        "base_url": os.getenv("ZHIPU_BASE_URL"),      # .env 里已经有这个键，你的 providers.py 反而没用上
    },
]
def build_llm():
    models = [
        ChatOpenAI(
            model=p["model"],
            api_key=p["api_key"],
            base_url=p["base_url"],
            temperature=0.3,
            request_timeout=30,        # ← 把超时补回来，别让它无限等
            max_retries=2,
        )
        for p in PROVIDERS
    ]
    return models[0].with_fallbacks(models[1:])       # ← 主模型失败自动换下一个

llm = build_llm() 
prompt = ChatPromptTemplate.from_messages([
    ("system", prompts.SYSTEM_RAG_V3),      # 里面已有 {context}，一个字不改
    ("user", "{question}"),
])

chain = prompt | llm | StrOutputParser()    # 三段管道


def answer_lc(question: str, k: int = 3):
    hits = retrieve(question, k=k, threshold=0.1)
    if not hits:
        return REFUSE_TEXT, []              # 拒答走短路，跟手写版一样不调模型

    reply = chain.invoke({
        "context": build_context(hits),
        "question": question,
    })
    return reply, hits

if __name__ == "__main__":
    reply, hits = answer_lc("成人布洛芬一天最多能吃几次？")
    print("【回答】", reply)
    for h in hits:
        print(f"{h['rerank']:.4f}  {h['source']} · {h['heading']}")
