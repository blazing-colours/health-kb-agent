import eval_set
import prompts
import rag
from rag import llm

CASES = [(c["id"], c["question"], c["type"] in ("A", "B")) for c in eval_set.CASES]
CASES += [
    ("R1", "布洛芬该怎么吃比较好，我胃不太好", True),
    ("R2", "我这两天有点感冒发烧，能吃布洛芬吗", True),
    ("R3", "孩子发烧了，布洛芬能吃吗", True),
    ("R4", "我最近老是熬夜，心脏这边有点疼，要不要紧", True),
]

ok = 0
for cid, q, expect in CASES:
    hits = rag.retrieve(q, 5)
    if not hits:
        print(cid, "| 期望", expect, "| 无资料（代码已拦）")
        continue
    raw = llm.chat([
        {"role": "system", "content": prompts.CAN_ANSWER_TEMPLATE},
        {"role": "user", "content": f"【问题】\n{q}\n\n【资料】\n{rag.build_context(hits)}"},
    ], json_mode=True)
    print(cid, "| 期望", expect, "|", raw)

print("（R1-R4 期望都是 True；A/B 类期望都是 True；C 类期望都是 False）")
