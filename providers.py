import json
import os
import time

from dotenv import load_dotenv
from openai import OpenAI
load_dotenv()       #将env内的环境变量                                                拿进来

class LLMProvider:
    #所有模型厂商的统一接口
    def chat(self, messages: list[dict], temperature: float = 0.0) ->str:
        raise NotImplementedError("子类必须实现chat")

    
class DeepSeekProvider(LLMProvider):

    def __init__(self,api_key:str,model:str="deepseek-chat"):  #这里的”deep-chat“只是一个默认值，当外部有参数传进来时，会自动替换这个值
        #这个函数的目的是造一个self对象，将配置都挂载在上面
        self.client = OpenAI(api_key=api_key,base_url="https://api.deepseek.com")
        self.model = model
        print("="*66)
        print(f"{self.client=}")
        print(self.model )
        print(api_key)
        print("="*66)
    def chat(self,messages:list[dict],temperature: float = 0.0) ->str:
        resp = self.client.chat.completions.create(
            model = self.model,
            messages = messages,
            temperature=temperature,
            stream= False
        )
        text=resp.choices[0].message.content
        return text
    
class ZHIPUProvider(LLMProvider):
    def __init__(self,api_key:str,model:str="glm-4.7-flash",base_url:str="https://open.bigmodel.cn/api/paas/v4"):
        self.client=OpenAI(api_key=api_key,base_url="https://open.bigmodel.cn/api/paas/v4")
        self.model = model
        print("="*66)
        print(f"{self.client=}")
        print(self.model )
        print(api_key)
        print("="*66)
    def chat(self,messages:list[dict],temperature: float = 0.0) ->str:
        resp = self.client.chat.completions.create(
            model = self.model,
            messages = messages,
            temperature=temperature,
            stream= False
        )
        text=resp.choices[0].message.content
        return text
        




