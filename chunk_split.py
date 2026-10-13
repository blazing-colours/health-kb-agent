from pathlib import Path

text = Path ("data/101_感冒与流感的区别.md").read_text(encoding="utf-8")

chunks = text.split("##")
print(len(chunks))
for c in chunks:
    print("---")
    print(repr(c))