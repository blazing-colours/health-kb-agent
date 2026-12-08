import jieba

s1 = "吃坏肚子拉了两天"
s2 = "##处理建议 腹泻两天要注意补液，防止脱水"

print("---不分词---")
print([s1])
print([s2])

print("分词后")
print(list(jieba.cut(s1)))
print(list(jieba.cut(s2)))
