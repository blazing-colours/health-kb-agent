"""集中管理所有 prompt 模板。

为什么单独放一个文件：
  1. prompt 会被反复修改，散落到业务代码里改起来像考古
  2. 同一个 prompt 会被多处复用（RAG / Agent / 评测）
  3. 评测要求"同一份 prompt 跑固定测试集"；prompt 一变，历史指标就不可比
"""

# ===== 1. 通用助手 =====
SYSTEM_ASSISTANT = "你是企业健康知识助手，回答简洁，专业"

# ===== 2. 信息抽取 =====
SYSTEM_EXTRACT = "你是信息抽取器，只输出json，不要任何多余文字"

EXTRACT_TEMPLATE = """从这句话里抽取健康信息：{text}
输出json,字段:
    -symptoms: 字符串数组，出现的症状
    -duration: 字符串，持续时间
"""

# ===== 3. 意图分类（D4 Agent 路由要用）=====
SYSTEM_INTENT = "你是意图分类器，只输出 json，不要任何多余文字"

INTENT_TEMPLATE = """判断下面这句话属于哪一类。
可选类别：症状咨询/用药咨询/就医建议/其他
只输出 json，格式：{"category": "类别名"}
用户输入：{text}
"""
