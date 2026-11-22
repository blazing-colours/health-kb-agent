import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import prompts
from providers import DeepSeekProvider,ZhipuProvider,LLMClient

from sentence_transformers import SentenceTransformer
from sentence_transformers import CrossEncoder

import chromadb

REFUSE_TEXT = "资料中未提及。"

reranker = CrossEncoder("BAAI/bge-reranker-base", local_files_only=True)

llm = LLMClient([
    DeepSeekProvider(api_key=os.getenv("DEEPSEEK_API_KEY"),model = os.getenv("deepseek_model")),
    ZhipuProvider(api_key=os.getenv("ZHIPU_API_KEY"),model = os.getenv("zhipu_model"))
])

model = SentenceTransformer("BAAI/bge-small-zh-v1.5", local_files_only=True)
client = chromadb.PersistentClient(path=".chroma")         ##直接取向量库存储好的向量坐标，不用再次切分文档
collection = client.get_or_create_collection(name = "health_kb")   ##创建一个数据库-collection 命名为”helth_kb"


# 【决策记录】threshold 曾试过 0.35：13 题实测 C 类最高 top1=0.3039、A/B 最低 0.4102，
# 中间取 0.35 可让 C 类 4/4 被代码拦下。但真实问法实测 4 条里被误拒 1 条
# （「布洛芬该怎么吃比较好，我胃不太好」）。
# 结论：相关性分数不能代替可答性判断——「够相关但没答案」会被误判成「不相关」。已撤回 0.1。

def retrieve(query:str , k:int = 5, threshold = 0.1) -> list[dict]:       #创建 检索 函数，传入参数为 问题和取前几名
    qv = model.encode(query).tolist()                     #将问题向量化 存入变量 qv
    res = collection.query(query_embeddings=[qv], n_results=k)   # 在向量库中队问题向量和库向量进行计算，把得到的结果（前k个distance最小的数据）赋值给对象res


    hits = []       #数据处理阶段
    for doc,meta,dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append(
            {
                "text":doc,
                "source":meta["source"],
                "heading":meta["heading"],
                "dist":dist,
            }
        )
    pairs = [(query,h["text"]) for h in hits]
    scores = reranker.predict(pairs)
    for h,s in zip(hits,scores):
        h["rerank"] = float(s)
    hits.sort(key = lambda h: h["rerank"],reverse=True)

    if not hits or hits[0]["rerank"] < threshold:              #当相关值过低（小于0.1）时，过滤掉
        return[]
    return hits

def build_context(hits:list[dict]) -> str:      #将检索后的结果编辑成 prompts
    parts = []
    for i,h in enumerate(hits,1):
        parts.append(f"[{i}] 来源:{h['source']}·{h['heading']}\n{h['text']}")  #因为这段文字要进prompt在其中{}会被视为“洞”,所以用[]包裹住i
    return "\n\n".join(parts)        #split是把字符串拆成列表，join是把列表拼凑成字符串


def answer(question: str,k: int = 3,system = prompts.SYSTEM_RAG_V3)  -> tuple[str, list[dict]]:
    hits = retrieve(question,k)

    if not hits:
        return REFUSE_TEXT ,[]
    
    context = build_context(hits)

    reply = llm.chat([
        {"role": "system","content":system.format(context = context)},
        {"role": "user", "content": question}
    ])

    print("【回答】",reply)
    print("【本次用到的资料】")
    for i,h in enumerate(hits,1):
        print(f"[{i}] {h['source']} · {h['heading']}")
    return reply,hits


if __name__=="__main__":
    answer("怎么区分感冒和发烧",3,system=prompts.SYSTEM_RAG_V3)
    print("="*60)
    answer("我熬夜两天感觉心脏疼是不是要猝死了",3,system=prompts.SYSTEM_RAG_V3)