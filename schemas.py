from pydantic import BaseModel
from typing import Literal


class SymptomExtract(BaseModel):
    symptoms: list[str]
    duration: str=""
class QuestionCategory(BaseModel):
    category: Literal["症状咨询", "用药咨询", "就医建议", "其他"]
class JudgeResult(BaseModel):
    answer_type : Literal["answered","refused"]
    reason : str

class FaithfulnessResult(BaseModel):
    claims : list[str]         # 回答里拆出来的所有结论
    unsupported : list[str]     # 其中在资料里找不到依据的
    besupported : list[str]      # 依据资料内容得出的（简单的数据计算等）
    reason : str 

class AskRequest(BaseModel):
    question : str
    k : int = 3
class SourceItem(BaseModel):
    source : str
    heading : str
    rerank : float
class AskResponse(BaseModel):
    answer: str
    refused: bool
    sources: list[SourceItem]
    latency_ms: int

class ChatRequest(BaseModel):
    question: str

class ChatResponse(BaseModel):
    answer: str
    queries: list[str]
    sources: list[SourceItem]
    refused: bool
    llm_calls: int      # 主链路：模型思考了几轮（= AIMessage 条数）
    tool_calls: int     # 工具执行了几次
    judge_calls: int    # 工具内部「能不能答」判断调了几次
    latency_ms: int
