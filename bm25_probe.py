#将RRF 分词器加入检索，测试其必要性，这是一个小demo，在主环节中还未加入


import jieba                                     # 中文分词
from rank_bm25 import BM25Okapi                  # BM25 打分器
from pipeline import build_chunks                # 你第 2 站写的函数


chunks = build_chunks("data")                    # 拿到全部块（含 source/heading/text）
print("总块数:", len(chunks))

# BM25 要吃"分好词的列表"，所以要先把每块切成词
STOP = set("的了是在和与也都就而及或有什么怎么为什么吗呢啊")

def cut(text):
    return [w for w in jieba.cut(text)
            if w.strip() and w not in STOP and w[0].isalnum()]   # ← 以符号开头的一律丢

docs = [cut(c["text"]) for c in chunks]
bm25 = BM25Okapi(docs)                           # 建索引（跟 SentenceTransformer 一样，建一次）

query = "对乙酰氨基酚和布洛芬哪个好？"

q_tokens = cut(query)
print("问题分词:", q_tokens)

scores = bm25.get_scores(q_tokens)               # 给库里每一块打一个分

# 按分数从高到低排，取前 5 的下标
ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

for i in ranked[:5]:
    c = chunks[i]
    print(f"{scores[i]:8.2f}  {c['source']} · {c['heading']}")
