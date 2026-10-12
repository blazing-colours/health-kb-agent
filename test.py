import os
from providers import DeepSeekProvider
from providers import ZHIpuProvider
DS_key = os.getenv("DEEPSEEK_API_KEY")
ZP_key = os.getenv("ZHIPU_API_KEY")
if not DS_key :
    raise SystemExit("没找到 DEEPSEEK_API_KEY，请先复制 .env.example 为 .env 并填入 key")
if not ZP_key :
    raise SystemExit("没找到 ZHIpu_API_KEY，请先复制 .env.example 为 .env 并填入 key")
p=DeepSeekProvider(api_key=DS_key ,model="deepseek-chat")
z=ZHIpuProvider(api_key=ZP_key,model="glm-4.7-flash")

print(p.chat([{"role":"system","content":"简洁，不超过十个字"},{"role":"user","content":"用一句话做傲娇的自我介绍"}],temperature=0.3))
print("!"*66)
print(z.chat([{"role":"system","content":"简洁，不超过十个字"},{"role":"user","content":"用一句话做傲娇的自我介绍"}],temperature=0.3))