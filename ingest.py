#路径对象初使用

from pathlib import Path

DATA_DIR = Path("data")      #目的是造出来一个指向对象文件夹的 路径对象

for path in DATA_DIR.glob("*.md"):     
    #glob 的作用是通配符匹配 这段代码的目的是将路径对象DATA_DIR指向的文件夹内所有的.md文档 的**路径**拿出来
    #也就是获得的所有的文档名字+目录   它相当于 终端 里的 “ls”
    text = path.read_text(encoding="utf-8")
    print(f"{path.name}->{len(text)}字")
