##numpy手写代码，带标题和不带标题的比较


from pipeline import build_chunks
from sentence_transformers import SentenceTransformer
import numpy as np 

chunks = build_chunks("data")
model = SentenceTransformer("BAAI/bge-small-zh-v1.5")

text_a = [c["text"] for c in chunks]
text_b = [c["text"].split("\n",1)[1] for c in chunks]

embs_a = model.encode(text_a)
embs_b = model.encode(text_b)

queries = [
     "吃坏肚子拉了两天",
    "布洛芬一天吃几次",
    "血压高平时要注意什么",
    "什么情况必须马上去医院",
]

for q in queries:
    print("="*66)
    print("问",q)
    qv = model.encode(q)
    for name,embs in [("A带标题",embs_a),("B去标题",embs_b)]:
        scores = embs @ qv
        order = np.argsort(scores)[::-1][:3]
        print(f"{name}:")
        for i in order:
            print(f"{scores[i]:.3f} | {chunks[i]['source']} | {chunks[i]['heading']}")
