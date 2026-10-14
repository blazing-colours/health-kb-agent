"""
D0 · 最小可跑 LLM 调用

跑通 3 件事：
  1. 流式输出（stream=True）        —— 体会"首字延迟"
  2. 结构化输出（强制 JSON）        —— 程序能解析的根基
  3. token 用量                     —— 成本的地基

准备：把 .env.example 复制成 .env，填上你的 DeepSeek API key
运行：.venv\\Scripts\\python.exe day0_hello_llm.py
"""

import json
import os
import time

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()       #将env内的环境变量                                                拿进来

api_key = os.getenv("DEEPSEEK_API_KEY")
if not api_key:
    raise SystemExit("没找到 DEEPSEEK_API_KEY，请先复制 .env.example 为 .env 并填入 key")

# DeepSeek 完全兼容 OpenAI 协议，所以直接复用 openai 的 SDK，只换 base_url。
# 面试点：这就是"多模型适配"的最基本形态 —— 协议兼容时，换 base_url + model 名即可。
client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")  

MODEL = "deepseek-chat"


def demo_1_streaming():
    use_stream =  True
    print("=" * 62)
    print("实验 1：流式输出  —— 盯住字符，它们是一个一个蹦出来的")
    print("=" * 62)

    t0 = time.time()
    first_token_at = None
    total_chars = 0
    
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "你是企业健康知识库的助手，回答简洁、专业。"},
            {"role": "user", "content": "用 3 句话说明什么是 RAG。"},
        ],
        stream=use_stream,
        temperature=0.3,
    )
    if use_stream:
        for chunk in resp:
            words = chunk.choices[0].delta.content
            if words:
                if first_token_at is None:
                    first_token_at = time.time() - t0         #计算首字延迟
                total_chars += len(words)
                print(words, end="", flush=True)
    else:
        text = resp.choices[0].message.content
        first_token_at = time.time() - t0         #计算首字延迟
        total_chars += len(text)
        print(text)

    total = time.time() - t0
    print()
    print(f"\n[首字延迟] {first_token_at:.2f}s   [总耗时] {total:.2f}s   [总字数] {total_chars}")
    print("→ 关键：总耗时并没有变。但首字延迟只有几百毫秒，体感是天壤之别。")
    print("  这就是流式的全部价值 —— 它不让你变快，它让你'看起来'快。\n")


def demo_2_json():
    print("=" * 62)
    print("实验 2：结构化输出  —— 让程序能稳定吃到数据")
    print("=" * 62)

    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "你是信息抽取器，只输出 JSON，不要任何多余文字。"},
            {
                "role": "user",
                "content": (
                    "从这句话抽取信息：'我咳嗽三天了，还伴有低烧，还变帅了。'"
                    "输出 json，字段：symptoms（字符串数组）、duration（字符串）。"
                ),
            },
        ],
        # 注意：用 json_object 模式时，prompt 里必须出现 "json" 这个词，否则部分模型会报错
        response_format={"type": "json_object"},
        temperature=0,  # 抽取任务：要确定，不要发挥
    )

    raw = resp.choices[0].message.content
    print("模型原始输出：")
    print(repr(raw))

    data = json.loads(raw)
    print("\njson.loads 解析成功：")
    print(data)
    print(f"symptoms = {data.get('symptoms')}   duration = {data.get('duration')}")
    print("→ 关键：AI 要接进业务系统，输出就必须是程序能吃的结构，而不是一段漂亮的话。\n")


def demo_3_usage():
    print("=" * 62)
    print("实验 3：token 用量  —— 成本的地基")
    print("=" * 62)

    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "一句话说明什么是 Embedding。"}],
        temperature=0,
    )
    print("回答：", resp.choices[0].message.content)

    u = resp.usage
    print(f"\n[prompt_tokens] {u.prompt_tokens}")
    print(f"[completion_tokens] {u.completion_tokens}")
    print(f"[total_tokens] {u.total_tokens}")

    # 价格以 DeepSeek 官网为准，下面两个数字只是占位示例（元 / 百万 token）
    PRICE_IN, PRICE_OUT = 2.0, 8.0
    cost = u.prompt_tokens / 1e6 * PRICE_IN + u.completion_tokens / 1e6 * PRICE_OUT
    print(f"[本次估算成本] {cost * 100:.6f} 分")
    print("→ 关键：LLM 应用的每一分钱都能算出来。算不出来，就不叫工程。\n")


if __name__ == "__main__":
    demo_1_streaming()
    demo_2_json()
    demo_3_usage()

    # ---------------------------------------------------------------
    # 做完上面的实验后，来做这 3 个破坏性实验（自己改，自己看现象）：
    #   1) 把 demo_1 的 temperature 改成 1.5 再跑 —— 输出有什么变化？为什么？
    #   2) 把 demo_2 的 response_format 那行删掉再跑 —— 模型还会只给 JSON 吗？
    #   3) 把 demo_1 的 stream 改成 False —— 首字延迟会变成多少？
    # 把三次现象记下来，这就是你今天"定向理论"的素材。
    # ---------------------------------------------------------------
