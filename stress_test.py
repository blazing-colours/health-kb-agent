import asyncio
import time

import httpx

URL = "http://127.0.0.1:8000/ask"
QUESTION = "成人布洛芬一天最多能吃几次？"
N = 10

QUESTIONS = [
    "成人布洛芬一天最多能吃几次？",
    "吃坏肚子拉了两天，该怎么办？",
    "高血压患者日常饮食要注意什么？",
    "感冒和流感怎么区分？",
    "孩子发烧38度5需要马上吃退烧药吗？",
    "头孢停药后多久能喝酒？",
    "长期熬夜对心脏有什么影响？",
    "失眠可以吃褪黑素吗？",
    "崴脚了第一时间该怎么处理？",
    "空腹能吃布洛芬吗？",
]


# async def：声明"这个函数会中途让开"（对应你的 retrieve，只是多了 async）
async def one(client, i):
    t0 = time.perf_counter()          # 记开始时间（api.py 第 13 行你也这么写）

    try:
        # await：发请求，等的那段时间把柜台让出去
        r = await client.post(
            URL,
            json={"question": QUESTIONS[i], "k": 3},
            timeout=120,
        )
        # 返回 4 个值：编号、状态码、耗时、None(表示没出错)
        return i, r.status_code, time.perf_counter() - t0, None

    except Exception as e:
        # 出错也当数据返回：编号、None(没有状态码)、耗时、错误类型名
        return i, None, time.perf_counter() - t0, f"{type(e).__name__}"


async def main():
    # 开一个连接池，用完自动关（就是 with open 的异步版）
    async with httpx.AsyncClient() as client:
        t0 = time.perf_counter()

        # 造 N 个待办 → 星号拆成参数 → gather 同时放出去 → 等全部回来
        results = await asyncio.gather(*[one(client, i) for i in range(N)])

        total = time.perf_counter() - t0

    ok = 0

    # 把每个四元组拆回四个变量（跟 rag.py:28 的 for doc,meta,dist 一样）
    for i, code, cost, err in results:
        if err:
            print(f"#{i:2d}  {cost:6.2f}s  异常 {err}")
        else:
            print(f"#{i:2d}  {cost:6.2f}s  HTTP {code}")
            if code == 200:
                ok += 1

    print(f"\n成功 {ok}/{N}   总墙钟 {total:.2f}s")


asyncio.run(main())     # 异步程序的入口，等于"点火"
