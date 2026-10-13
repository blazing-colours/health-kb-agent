import os

from dotenv import load_dotenv
from openai import OpenAI
load_dotenv()#将env内的环境变量拿进来

class LLMProvider:
    #所有模型厂商的统一接口
    def __init__(self,api_key:str,model:str,base_url:str): 
        # 我只负责填 DeepSeek 的 base_url，其余交给父类
        self.client = OpenAI(api_key=api_key,base_url=base_url,timeout=30,max_retries=2)
        self.model = model

    def chat(self,messages:list[dict],temperature: float = 0.0, json_mode:bool = False) ->str:
        kwargs = {"response_format":{"type":"json_object"}} if json_mode else {}
        resp = self.client.chat.completions.create(
            model = self.model,
            messages = messages,
            temperature=temperature,
            stream= False,
            **kwargs
        )
        return resp.choices[0].message.content

    
class DeepSeekProvider(LLMProvider):

    def __init__(self,api_key:str,model:str): 
        #这个函数的目的，将配置都挂载在已经造好的self对象上面
        super().__init__(api_key, model,"https://api.deepseek.com")

    
class ZhipuProvider(LLMProvider):
    def __init__(self,api_key:str,model:str):
        super().__init__(api_key,model,"https://open.bigmodel.cn/api/paas/v4")
        

class LLMClient:
    """对外只暴露这一个入口，拿一串provider，按照顺序逐个试"""
    def __init__(self,providers:list):
        self.providers = providers
    def chat(self,messages:list[dict],temperature:float = 0.0, json_mode:bool=False) ->str:
        last_error = None
        for o in self.providers:
            try:
                return o.chat(messages,temperature=temperature,json_mode=json_mode)
            except Exception as e:
                last_error = e
                print(f"[降级]{o.__class__.__name__}失败：{type(e).__name__}")
        raise RuntimeError("所有provider都失败了") from last_error




