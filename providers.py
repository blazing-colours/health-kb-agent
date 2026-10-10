import json
import os
import time

from dotenv import load_dotenv
from openai import OpenAI
load_dotenv()       #将env内的环境变量                                                拿进来

class LLMProvider:
    #所有模型厂商的统一接口
    def __init__(self,api_key:str,model:str,base_url:str):  #这里的”deep-chat“只是一个默认值，当外部有参数传进来时，会自动替换这个值
        #这个函数的目的是造一个self对象，将配置都挂载在上面
        self.client = OpenAI(api_key=api_key,base_url=base_url)
        self.model = model

    def chat(self,messages:list[dict],temperature: float = 0.0) ->str:
        resp = self.client.chat.completions.create(
            model = self.model,
            messages = messages,
            temperature=temperature,
            stream= False
        )
        return resp.choices[0].message.content

    
class DeepSeekProvider(LLMProvider):

    def __init__(self,api_key:str,model:str):  #这里的”deep-chat“只是一个默认值，当外部有参数传进来时，会自动替换这个值
        #这个函数的目的是造一个self对象，将配置都挂载在上面
        super().__init__(api_key, model,"https://api.deepseek.com")

    
class ZHIPUProvider(LLMProvider):
    def __init__(self,api_key:str,model:str):
        super().__init__(api_key,model,"https://open.bigmodel.cn/api/paas/v4")
        






