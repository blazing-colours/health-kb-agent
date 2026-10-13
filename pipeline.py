from pathlib import Path

DATA_DIR = "data"         #创建路径对象，指向文件夹data



def chunk_by_heading(text:str) -> list[str]:                   #对单个.md文档的按标题切分函数
    parts = text.split("\n## ")           
    chunks = []                                 #先定义一个空列表，放以后得到的数据
    for p in parts:
        p = p.strip()
        if not p:            #非运算符，有内容的p是ture not 后是False.不跳过，空字符串则continue跳过
            continue
        if p.startswith("## "):       #如果p是以##开头的切分段，那就不需要补标题，直接append进列表
            chunks.append(p)
        else:
            chunks.append("## " + p)            ##不丢掉标题的切法，为了保证文档的完整性。 split()切开后会把被切的内容抹除
    return chunks                    #返回列表，这就是切开后的结果

def build_chunks(data_dir: str) -> list[dict]:           ##这是给每一个chunks加上来源表头的函数
    all_chunks = []
    for path in Path(data_dir).glob("*.md"):          ##在data里遍历所有.md文档 获得其路径+文件名
        text = path.read_text(encoding="utf-8")       ##将存在硬盘里的文档内容解码为中文
        for c in chunk_by_heading(text):            ##对每一个.md文档依次进行切分，切分后的结果存在c内
            heading = c.split("\n")[0].removeprefix("## ")  #切分段按 换行符 再切一次 取第一个元素（第一行）将开头的##去掉
                                                        #其实这里也是因为每个切分段的格式是 标题\n正文的格式排列的，如果不是这个格式，还需要换方法取heading
            all_chunks.append({                     #保存数据，每过一个循环，就会把切分好的数据存进all_chunks[]中                   
                "source":path.name,
                "heading": heading,
                "text": c,
            })
    return all_chunks                           #这是一个列表。表内的每个元素都是一个字典，一共四*八个元素，每个都是一个切分段


if __name__ == "__main__":

    chunks = build_chunks(DATA_DIR)
    print("总块数：",len(chunks))
    for c in chunks:       
        print(f"{c['source']} | {c['heading']} | {len(c['text'])}字")
        print(f"{c['text']}")