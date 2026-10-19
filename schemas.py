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