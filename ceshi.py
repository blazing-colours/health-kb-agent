from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("BAAI/bge-small-zh-v1.5")

sentences = [
    "我咳嗽三天了",
    "咳了三天，还伴有低烧",
    "咳嗽老不好怎么办",
    "今天股市大涨",
    "布洛芬一天吃几次",
]

embs = model.encode(sentences)

for s, e in zip(sentences, embs):
    sim = float(np.dot(e, embs[0]))
    print(f"{sim:.3f}  {s}")
