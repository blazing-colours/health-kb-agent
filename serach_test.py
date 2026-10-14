from pipeline import build_chunks
from sentence_transformers import SentenceTransformer
import numpy as np

chunks = build_chunks("data")
model = SentenceTransformer("BAAI/bge-small-zh-v1.5")

texts = [c["text"] for c in chunks]
embs = model.encode(texts)



query = "吃坏肚子拉了两天"
q = model.encode(query)


scores = embs @ q         ##把RAG得出的语义向量坐标和用户提问的问题的向量坐标做 点积 得到 两者的向量余弦相似度
print(scores)             ##把余弦相似度的坐标类比为分数，越高越接近

order = np.argsort(scores)[::-1]     ##对这些分数进行排序 [::-1]代表从大到小排
 
for i in order[:3]:                 ##取order内的前三个索引，就是要拿Top3的数据
    print (f"{scores[i]:.3f} {chunks[i]['source']} | {chunks[i]['heading']}")