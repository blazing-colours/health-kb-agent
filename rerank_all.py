import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import eval_set
import rag
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("BAAI/bge-reranker-base")

rows = []
for case in eval_set.CASES:
    q = case["question"]                                    # ① 从题集里拿问题
    hits = rag.retrieve(q, 3,threshold=-999)                # ② 向量召回 3 条     threshold=-999 -阈值是业务逻辑，诊断脚本不该继承业务逻辑。
    pairs = [(q, h["text"]) for h in hits]                  # ③ 拼成 (问题, 资料)
    scores = reranker.predict(pairs)                        # ④ 交叉编码器打分

    best = scores.argmax()                                  # ⑤ 分数最高的那个的下标

    rows.append({
        "id": case["id"],
        "type": case["type"],
        "top1": float(scores[best]),
        "heading": hits[best]["heading"],
    })

print("ID    类型  top1分数    命中的小节")
print("-" * 50)
for r in rows:
    print(f"{r['id']:<5} {r['type']:<4} {r['top1']:+.4f}    {r['heading']}")

print()
for t in ["A", "B", "C"]:
    vals = [r["top1"] for r in rows if r["type"] == t]
    print(f"{t} 类：min={min(vals):+.4f}  max={max(vals):+.4f}")

c_max = max(r["top1"] for r in rows if r["type"] == "C")
ab_min = min(r["top1"] for r in rows if r["type"] != "C")
print()
print(f"C 类最高 = {c_max:+.4f}   |   A/B 类最低 = {ab_min:+.4f}")
if ab_min > c_max:
    print(f"✅ 无重叠 → 阈值可设在 {c_max:+.4f} ~ {ab_min:+.4f} 之间")
else:
    print("❌ 有重叠 → bge-reranker-base 不足以做拒答判据")
