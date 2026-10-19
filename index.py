##用chroma来计算向量


from pipeline import build_chunks
from sentence_transformers import SentenceTransformer
import chromadb

chunks = build_chunks("data")
model = SentenceTransformer("BAAI/bge-small-zh-v1.5")


client = chromadb.PersistentClient(path = ".chroma")      ##落盘，保证重启终端它还在
try:
    client.delete_collection("health_kb")
    print("已删除旧的 health_kb")
except Exception:
    print("没有旧库，直接新建")

collection = client.get_or_create_collection(name = "health_kb") ##有就拿来用，没有就建一个新的

ids = [f"c{i}" for i in range(len(chunks))]          ##记录编号，相当于数据库主键
texts = [c["text"] for c in chunks]
metas = [{"source": c["source"],"heading":c["heading"]} for c in chunks]
embs = model.encode(texts).tolist()       ##tolist() 将向量或其他格式转换成list列表格式  因为chroma不认numpy数组，

collection.upsert(ids = ids, embeddings = embs, documents = texts, metadatas = metas)   ##upsert： 有就覆盖，无则新增
##库里的内容 ： 编号、向量、正文、元数据
print("库里现有：", collection.count())      


qv = model.encode("平时要注意什么").tolist()

res = collection.query(
    query_embeddings=[qv],
    n_results=3,
    where={"source": "606_高血压日常管理.md"},  #只有在"你确定答案就落在这个子集里"的时候，才加 where。  但是wher真正厉害的地方在于 数据隔离
)

for doc,meta,dist in zip(res["documents"][0],res["metadatas"][0],res["distances"][0]):
    print(f"{dist:.4f}|{meta['source']}|{meta['heading']}")
