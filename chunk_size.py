from pathlib import Path

text = Path ("data/101_感冒与流感的区别.md").read_text(encoding="utf-8")

size = 50
for i in range(0,len(text),size):
    print(f"=== 第{i//size + 1}块 ===")
    print(text[i : i + size])