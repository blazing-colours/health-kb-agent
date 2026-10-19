import os
import prompts
from providers import DeepSeekProvider,ZhipuProvider,LLMClient

from sentence_transformers import SentenceTransformer
import chromadb
llm = LLMClient([
    DeepSeekProvider(api_key=os.getenv("DEEPSEEK_API_KEY"),model = os.getenv("deepseek_model")),
    ZhipuProvider(api_key=os.getenv("ZHIPU_API_KEY"),model = os.getenv("zhipu_model"))
])

model = SentenceTransformer("BAAI/bge-small-zh-v1.5", local_files_only=True)
client = chromadb.PersistentClient(path=".chroma")         ##直接取向量库存储好的向量坐标，不用再次切分文档
collection = client.get_or_create_collection(name = "health_kb")   ##创建一个数据库-collection 命名为”helth_kb"

def retrieve(query:str , k:int = 3) -> list[dict]:         #创建 检索 函数，传入参数为 问题和取前几名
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
    return hits
def build_context(hits:list[dict]) -> str:      #将检索后的结果编辑成 prompts
    parts = []
    for i,h in enumerate(hits,1):
        parts.append(f"[{i}] 来源:{h['source']}·{h['heading']}\n{h['text']}")  #因为这段文字要进prompt在其中{}会被视为“洞”,所以用[]包裹住i
    return "\n\n".join(parts)        #split是把字符串拆成列表，join是把列表拼凑成字符串


def answer(question: str,k: int = 3)  -> str:
    hits = retrieve(question,k)
    context = build_context(hits)

    reply = llm.chat([
        {"role": "system","content":prompts.SYSTEM_RAG_V2.format(context = context)},
        {"role": "user", "content": question}
    ])

    print("【回答】",reply)
    print("【本次用到的资料】")
    for i,h in enumerate(hits,1):
        print(f"[{i}] {h['source']} · {h['heading']}")
    return reply


if __name__=="__main__":
    answer("怎么区分感冒和发烧",3)
    print("="*60)
    answer("我熬夜两天感觉心脏疼是不是要猝死了")