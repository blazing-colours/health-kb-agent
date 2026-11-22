import time
import agent
from fastapi import FastAPI

import rag
import schemas

app = FastAPI(title="健康知识库助手")

from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


print("[BOOT] api.py 已加载 | ask 端点: def（线程池）")



@app.post("/ask", response_model=schemas.AskResponse)
def ask(req: schemas.AskRequest):        # ← 现在用同步 def，FastAPI 会自动甩线程池=
    t0 = time.perf_counter()
    reply, hits = rag.answer(req.question, k=req.k)
    latency_ms = int((time.perf_counter() - t0) * 1000)

    return schemas.AskResponse(
        answer=reply,
        refused=(reply == rag.REFUSE_TEXT),
        sources=[
            schemas.SourceItem(
                source=h["source"],
                heading=h["heading"],
                rerank=h["rerank"],
            )
            for h in hits
        ],
        latency_ms=latency_ms,
    )

@app.post("/chat",response_model=schemas.ChatResponse)
def chat(req: schemas.ChatRequest):
    t0 = time.perf_counter()
    reply,meta = agent.answer_agent(req.question)
    return schemas.ChatResponse(
        answer=reply,
        latency_ms=int((time.perf_counter() - t0) * 1000),
        **meta,
    )