import os

from dotenv import load_dotenv                 # 必须显式调，别指望 providers.py 帮你调（它被 import 才会执行）
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv()                                   # 读 .env → 但必须在 getenv 之前执行

llm = ChatOpenAI(
    model=os.getenv("deepseek_model"),          # 跟 providers.py 用同一个 .env 键，别硬编码
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
    temperature=0.3,
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个简洁的助手。"),
    ("user", "{question}"),                     # ← 占位符，不是 Python 变量
])

chain = prompt | llm                            # 管道：prompt 的输出喂给 llm
result = chain.invoke({"question": "用一句话说明什么是 RAG"})

print(type(result))                             # AIMessage 对象，不是 str
print(result.content)                           # 字符串在 .content 里
