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