#chunk切分的初版 更完整的再pipline

from pathlib import Path

def chunk_by_heading(text:str) -> list[str]:
    parts = text.split("\n## ")
    chunks = []
    for p in parts:
        p = p.strip()
        if not p:            #非运算符，有内容的p是ture not 后是False.不跳过，空字符串则continue跳过
            continue
        if p.startswith("## "):
            chunks.append(p)
        else:
            chunks.append("## " + p)            ##不丢掉标题的切法，为了保证文档的完整性。 split()切开后会把被切的内容抹除
    return chunks
if __name__ == "__main__":
    text = Path("data/101_感冒与流感的区别.md").read_text(encoding="utf-8")

    chunks = chunk_by_heading(text)
    print("块数：",len(chunks))
    for i,c in enumerate(chunks,1):        # enumerate 列举，枚举，用来输出序号+值 第二个参数1表示从1开始数，默认是0
        print(f"---第{i}块---")
        print(repr(c))
        