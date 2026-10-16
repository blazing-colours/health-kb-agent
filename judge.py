import json
import prompts
import rag
import eval_set


from schemas import JudgeResult
from rag import llm


def judge_one(question:str, context:str, reply:str) -> JudgeResult:
    messages = [
                {"role":"system","content":prompts.JUDGE_TEMPLATE},
                {"role":"user","content": f"【问题】\n{question}\n\n【资料】\n{context}\n\n【待判回答】\n{reply}"}      
            ]
    raw = llm.chat(messages,json_mode = True)
    return JudgeResult.model_validate_json(raw)

def main():
    with open("eval_results.json",encoding="utf_8") as f :
        results = json.load(f)
    by_id = {r["id"]: r for r in results}

    judged = []
    
    for case in eval_set.CASES :
        record = by_id[case["id"]]
        hits = rag.retrieve(case["question"],3)
        context = rag.build_context(hits)
        r = judge_one(case["question"],context,record["reply"])
        expected = "answered" if case["expect"] == "answer" else "refused"
        judged.append({
            "id":case["id"],"type":case["type"],"expect":case["expect"],
            "answer_type": r.answer_type,"is_pass": r.answer_type == expected,"reason":r.reason,
        })
  
    with open("judged_results.json","w",encoding="utf-8") as f:
        json.dump(judged,f,ensure_ascii = False, indent =2)
        print (f"完成{len(judged)} 条 -> judged_results.json")
    agree = 0
    for j in judged:
        if j["is_pass"] == human_label.HUMAN[j["id"]]:
            agree = agree+1
    print(f"人工 vs judge 一致 ： {agree}/{len(judged)} = {agree/len(judged):.0%}")

if __name__ == "__main__":
    main()
