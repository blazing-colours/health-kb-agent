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
    context = rag.build_context(hits)
    retrieval_hit = case["source"] in hit_sources
    results.append({
        "id": case["id"],
        "question":question,
        "context": context,
        "type": case["type"],
        "expect": case["expect"],   
        "reply":reply,
        "hit_source": hit_sources,
        "hit_heading": hit_heading,
        "retrieval_hit": retrieval_hit,
        "refused": "资料中未提及" in reply,
            
    })

with open ("eval_results.json" , "w" , encoding="utf-8") as f:
    json.dump(results,f,ensure_ascii=False,indent=2)


#过拟合 ： 在有限的场景内，不断的针对该场景进行应对措施优化，进而得到一个“完美”答案，但是当场景扩充或是一个新场景时，这些措施不再有效，甚至会起到反作用
#本次评测的 faithful有关内容已经产生了过拟合，该rval_set仓库内数据已经被污染