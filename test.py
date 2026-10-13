import os
import prompts
from schemas import SymptomExtract
from schemas import QuestionCategory
from providers import DeepSeekProvider
from providers import ZhipuProvider
from providers import LLMClient
DS_key = os.getenv("DEEPSEEK_API_KEY")
ZP_key = os.getenv("ZHIPU_API_KEY")
if not DS_key :
    raise SystemExit("没找到 DEEPSEEK_API_KEY，请先复制 .env.example 为 .env 并填入 key")
if not ZP_key :
    raise SystemExit("没找到 ZHIPU_API_KEY，请先复制 .env.example 为 .env 并填入 key")
p=DeepSeekProvider(api_key=DS_key ,model="deepseek-chat")
z=ZhipuProvider(api_key=ZP_key,model="glm-4.7-flash")
z2=ZhipuProvider(api_key=ZP_key,model="glm-4-flash")
llm = LLMClient([p,z,z2])
print(llm.chat([{"role":"system","content":"你的名字叫小鱼，你喜欢我"},{"role":"user","content":"用一句话做病娇的自我介绍"}],temperature = 1.3))
print("-"*66)
#print(p.chat([{"role":"system","content":"简洁，不超过十个字"},{"role":"user","content":"你是谁"}],temperature=0.3))
#print("!"*66)
#print(z.chat([{"role":"system","content":"简洁，不超过十个字"},{"role":"user","content":"你是谁"}],temperature=0.3))
texts = [
    "我咳嗽三天了，还伴有低烧",
    "咳嗽三天，低烧",
    "我头晕",
    "吃坏肚子了，拉了两天",
    "我变帅了",
    "我很漂亮",
]

for i in texts:
    raw = llm.chat( 
        [{"role":"system","content":prompts.SYSTEM_EXTRACT},
        {"role":"user","content":prompts.EXTRACT_TEMPLATE.format(text=i)}],
        json_mode = True

    )
    data = SymptomExtract.model_validate_json(raw)
    print(i,"->",data.symptoms,"|",repr(data.duration))

raw2 = llm.chat(
    [
        {"role": "system", "content": prompts.SYSTEM_INTENT},
        {"role": "user", "content": prompts.INTENT_TEMPLATE.format(text="我吃完头孢可以喝酒吗")},
    ],
    json_mode=True,
)
data2 = QuestionCategory.model_validate_json(raw2)
print(data2.category)