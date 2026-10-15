import eval_set
import  json
import rag
hits = []
results = []
for case in eval_set.CASES:
    question = case["question"]
    reply = rag.answer(question,3)
    hits = rag.retrieve(question,3)
    hit_sources = [h["source"] for h in hits]      # 把检索回来的 source 列出来
    hit_heading = [h["heading"] for h in hits]
    retrieval_hit = case["source"] in hit_sources
    results.append({
        "id": case["id"],
        "type": case["type"],
        "expect": case["expect"],   
        "reply":reply,
        "hit_source": hit_sources,
        "hit_heading": hit_heading,
        "retrieval_hit": retrieval_hit,
        "retrieval_hit": retrieval_hit,
        "refused": "资料中未提及" in reply,
        "state": "命中" if "[" in reply else "未命中"
            
    })

with open ("eval_results.json" , "w" , encoding="utf-8") as f:
    json.dump(results,f,ensure_ascii=False,indent=2)

