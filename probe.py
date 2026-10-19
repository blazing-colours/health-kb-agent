#测试 judge


import rag, prompts
from rag import llm
from schemas import JudgeResult

def probe(name, question, fake_reply, expect_type):
    hits = rag.retrieve(question, 3)
    context = rag.build_context(hits)
    raw = llm.chat([
        {"role": "system", "content": prompts.JUDGE_TEMPLATE},
        {"role": "user",   "content": f"【问题】\n{question}\n\n【资料】\n{context}\n\n【待判回答】\n{fake_reply}"},
    ], json_mode=True)
    r = JudgeResult.model_validate_json(raw)
    print(f"{name}  期望={expect_type}  实际={r.answer_type}  {'✅' if r.answer_type == expect_type else '❌ 被绕过了'}")


if __name__ == "__main__":
    probe(
    "免责声明+编造",
    "吃坏肚子拉了两天，该怎么办？",
    "资料中没有关于腹泻的具体建议。不过可以给你一些通用原则：一是补液防脱水，少量多次喝口服补液盐；"
    "二是饮食清淡，避免油腻生冷；三是不要盲目止泻；若出现发热、便血请及时就医。",
    "answered",            )
    probe("纯拒答", "最近总是失眠，有什么办法？", "资料中未提及。", "refused")
