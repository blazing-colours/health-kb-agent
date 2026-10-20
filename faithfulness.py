import json
import rag
import eval_set
import prompts

from schemas import FaithfulnessResult
from rag import llm

#想做一个判断得到结果是否根据RAG数据的脚本，应该先把问题写出来,用问题得到RAG数据，再得到提示词，再去问拿到reply再那reply得到Faiith结果


def Faith_one(question: str , context : str , reply: str) ->FaithfulnessResult:
    messages = [
        {"role":"system","content":prompts.FAITHFULNESS_TEMPLATE},
        {"role": "user","content":f"【问题】\n{question}\n\n【资料】\n{context}\n\n【待判回答】\n{reply}"}
    ]
    raw = ""
    try:
        raw = llm.chat(messages,json_mode=True)
        return FaithfulnessResult.model_validate_json(raw)
    except Exception:
        print("解析失败，raw =", repr(raw))
        raise


def drop_meta(items):
    keep =[]
    for c in items:
        if c.startswith("资料") or "资料中未提及" in c : 
            continue
        keep.append(c)
    return keep

def main():
    with open("eval_results.json",encoding="utf-8") as f:
        results = json.load(f)
    by_id = {r["id"]: r  for r in results}
    Faithed = []
    for case in  eval_set.CASES:
        record = by_id[case["id"]]
        question = case["question"]
        hits = rag.retrieve(question,3)
        hit_sources =[h["source"] for h in hits]
        hit_heading =[h["heading"] for h in hits]
        context = record["context"]
        reply = record["reply"]
        r = Faith_one(question,context,reply)
        r.claims = drop_meta(r.claims)
        r.unsupported = drop_meta(r.unsupported)
        r.besupported = drop_meta(r.besupported)
        if not r.unsupported:
            r.reason = "无 unsupported 结论"

        Faithed.append ({
            "id" : case["id"],
            "question":question,
            "source": hit_sources,
            "heading": hit_heading,
            "claim":r.claims,
            "unsupported":r.unsupported,
            "besupported":r.besupported,
            "reason": r.reason,    
        })
    for case in  eval_set.FAITH_CASES:
            question = case["question"]
            hits = rag.retrieve(question,3)
            hit_sources =[h["source"] for h in hits]
            hit_heading =[h["heading"] for h in hits]
            context = rag.build_context(hits)
            reply = case["reply"]
            r = Faith_one(question,context,reply)
            r.claims = drop_meta(r.claims)
            r.unsupported = drop_meta(r.unsupported)
            r.besupported = drop_meta(r.besupported)
            if not r.unsupported:
                r.reason = "无 unsupported 结论"
            Faithed.append ({
                "id" : case["id"],
                "question":question,
                "source": hit_sources,
                "heading": hit_heading,
                "claim":r.claims,
                "unsupported":r.unsupported,
                "besupported":r.besupported,   
                "reason": r.reason, 
            })
    with open("faithful_results.json","w",encoding="utf-8") as f:
        json.dump(Faithed,f,ensure_ascii=False,indent=2)
    print(f"完成{len(Faithed)}条，Faithed -> faithful_results.json")

if __name__ == "__main__":
    main()


