from pipeline import build_chunks
from sentence_transformers import SentenceTransformer
import numpy as np

chunks = build_chunks("data")
model = SentenceTransformer("BAAI/bge-small-zh-v1.5")

texts = [c["text"] for c in chunks]
embs = model.encode(texts)

query = "吃坏肚子拉了两天"
q = model.encode(query)

scores = embs @ q
order = np.argsort(scores)[::-1]

for i in order[:3]:
    print (f"{scores[i]:3f} {chunks[i]['source']} | {chunks[i]['heading']}")