

for i,c in enumerate(["甲","乙","丙","丁"],1):
    print(i,c)


d = {"source": "a.md", "heading": "症状区别", "text": "正文"}

for x in d:              # 只准备了一个位置
    print(x)             # ← 打出来的是什么？

for k, v in d.items():   # 这次是两个位置
    print(k, "=", v)



