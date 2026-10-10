import json
import os
import time

from dotenv import load_dotenv
from openai import OpenAI
load_dotenv()       #将env内的环境变量                                                拿进来

api_key = os.getenv("DEEPSEEK_API_KEY")
if not api_key:
    raise SystemExit("没找到 DEEPSEEK_API_KEY，请先复制 .env.example 为 .env 并填入 key")
client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

MODEL = "deepseek-chat"



def deepseek_chat(message: list[dict],temperature: float = 0.0) -> str:
    """发一次请求，返回模型的文本回复"""
    resp = client.chat.completions.create(
        model=MODEL,
        messages=message,
        temperature = temperature,
        stream=False,
    )
    text=resp.choices[0].message.content
    return text
