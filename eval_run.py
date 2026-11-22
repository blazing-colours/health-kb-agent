import eval_set
import json
import rag
import prompts
import sys

VER = sys.argv[1] if len(sys.argv) > 1 else "v3"
K = int(sys.argv[2]) if len(sys.argv) > 2 else 3

SYSTEMS = {"v1": prompts.SYSTEM_RAG_V1, "v2": prompts.SYSTEM_RAG_V2, "v3": prompts.SYSTEM_RAG_V3}
SYS = SYSTEMS[VER]


results = []
for case in eval_set.CASES:
    question = case["question"]
    reply,hits= rag.answer(question,K,system=SYS)
    hit_sources = [h["source"] for h in hits]      # 把检索回来的 source 列出来
    hit_heading = [h["heading"] for h in hits]
    context = rag.build_context(hits)
    pairs = list(zip(hit_sources, hit_heading))
    retrieval_hit = (case["source"], case["heading"]) in pairs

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
        "refused": reply == rag.REFUSE_TEXT,
            
    })

with open (f"eval_results_{VER}_k{K}.json" , "w" , encoding="utf-8") as f:
    json.dump(results,f,ensure_ascii=False,indent=2)


#过拟合 ： 在有限的场景内，不断的针对该场景进行应对措施优化，进而得到一个“完美”答案，但是当场景扩充或是一个新场景时，这些措施不再有效，甚至会起到反作用
#本次评测的 faithful有关内容已经产生了过拟合，该rval_set仓库内数据已经被污染