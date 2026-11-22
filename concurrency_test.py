# 预测（跑之前填）：
# 单请求耗时 T ≈ ___ 秒
# 3 并发总墙钟 total ≈ ___ 秒  （更接近 sum 还是更接近 max？）
# 理由：___



import asyncio
import time

import httpx

URL = "http://127.0.0.1:8000/ask"
QUESTION = "成人布洛芬一天最多能吃几次？"


async def one(client):
    t0 = time.perf_counter()
    r = await client.post(URL, json={"question": QUESTION, "k": 3})
    r.raise_for_status()          # ← 状态码不是 2xx 就直接炸，别让它静默通过
    return time.perf_counter() - t0


async def main():
    async with httpx.AsyncClient(timeout=120) as client:
        t0 = time.perf_counter()
        costs = await asyncio.gather(*[one(client) for _ in range(3)])
        total = time.perf_counter() - t0

    for i, c in enumerate(costs, 1):
        print(f"请求{i}: {c:.2f}s")
    ordered = sorted(costs)
    print("单体(升序):", [round(x, 2) for x in ordered])
    print(f"最大/最小 = {ordered[-1] / ordered[0]:.2f}   （≈1 真并发, ≈3 排队）")
    print(f"总墙钟: {total:.2f}s")


asyncio.run(main())
