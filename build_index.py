"""
建知识库索引
=============
把 docs/ 里的文档切块、向量化，存进 vectorstore/。

用法：
    python build_index.py

以后往 docs/ 里加了新文档（PDF/TXT/MD），重新跑一次这条命令即可。
"""

import sys

from rag_tool import build_index

if __name__ == "__main__":
    ok = build_index()
    sys.exit(0 if ok else 1)
