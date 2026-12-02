"""
RAG 模块：把本地文档变成 Agent 能检索的知识库
================================================
两个能力：
1. build_index()      —— 读 docs/ 里的文档 -> 切块 -> 用 BGE 转成向量 -> 存进 FAISS
2. search_knowledge   —— 一个 @tool，Agent 可以调用它去知识库里查资料

关键概念：
- 嵌入模型(embedding)：把文字变成一串数字向量，语义相近的向量距离近
- 向量库(FAISS)：存这些向量，并按"距离最近"快速找回来
- 切块(chunk)：整篇文章太长塞不进模型，切成 500 字左右的小块，检索时才精准
"""

import json
import os

# BGE 模型从 HuggingFace 下载，国内直连很慢，走镜像站（必须在导入前设置）
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from pathlib import Path

from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

BASE_DIR = Path(__file__).parent
DOCS_DIR = BASE_DIR / "docs"
INDEX_DIR = BASE_DIR / "vectorstore"

# BGE-small-zh-v1.5：中文小模型，约 95MB，CPU 上跑得动，效果够用
# 优先用 download_model.py 下到 models/ 里的本地副本，没有才退回在线模型名
EMBED_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
LOCAL_MODEL_DIR = BASE_DIR / "models" / "bge-small-zh-v1.5"


def _model_ref() -> str:
    """有本地模型就用本地路径，没有就用在线模型名（会走 HF 下载）"""
    if (LOCAL_MODEL_DIR / "config.json").exists():
        return str(LOCAL_MODEL_DIR)
    return EMBED_MODEL_NAME

# BGE 官方建议：检索时给 query 加这个前缀，召回率会更好
BGE_QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："

_embeddings = None
_vectorstore = None


def get_embeddings():
    """懒加载嵌入模型（第一次调用才加载，避免每次 import 都吃内存）"""
    global _embeddings
    if _embeddings is None:
        ref = _model_ref()
        print(f"[RAG] 加载嵌入模型 {ref} ...")
        _embeddings = HuggingFaceEmbeddings(
            model=ref,
            encode_kwargs={"normalize_embeddings": True},  # 归一化后可用余弦相似度
            # BGE 中文模型的规定动作：query 侧要加检索指令前缀，文档侧不加。
            # 漏了这行，query 和文档就落在两个语义空间里，向量召回会明显变差。
            # 新版 langchain-huggingface 去掉了 query_instruction 参数，
            # 改为透传给 SentenceTransformer.encode 的 prompt。
            query_encode_kwargs={"prompt": "为这个句子生成表示以用于检索相关文章："},
        )
        print("[RAG] 模型加载完成")
    return _embeddings


def load_documents():
    """读取 docs/ 下所有 txt / md / pdf，返回 [(文本, 来源), ...]"""
    items = []
    if not DOCS_DIR.exists():
        return items

    for p in sorted(DOCS_DIR.rglob("*")):
        suffix = p.suffix.lower()
        try:
            if suffix in (".txt", ".md"):
                text = p.read_text(encoding="utf-8", errors="ignore")
                if text.strip():
                    items.append((text, p.name))
            elif suffix == ".pdf":
                from pypdf import PdfReader
                reader = PdfReader(str(p))
                for i, page in enumerate(reader.pages, start=1):
                    t = page.extract_text() or ""
                    if t.strip():
                        items.append((t, f"{p.name} 第{i}页"))
        except Exception as e:
            print(f"[RAG] 跳过 {p.name}：{e}")
    return items


def build_index():
    """建索引：读文档 -> 切块 -> 向量化 -> 存盘"""
    from langchain_core.documents import Document
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    print(f"[RAG] 扫描目录 {DOCS_DIR}")
    items = load_documents()
    if not items:
        print("[RAG] docs/ 里没找到可用的文档（支持 .txt / .md / .pdf）")
        return False

    # 中文友好的切分符号，优先按段落切，其次按句号切
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=80,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
    )

    documents = []
    for text, source in items:
        for i, chunk in enumerate(splitter.split_text(text), start=1):
            documents.append(
                Document(
                    page_content=chunk,
                    # idx 是全局块编号，用于混合检索时把向量结果和 BM25 结果对齐
                    metadata={"source": source, "chunk": i, "idx": len(documents)},
                )
            )

    print(f"[RAG] 读到 {len(items)} 段原始内容，切成 {len(documents)} 个文本块")

    vs = FAISS.from_documents(documents, get_embeddings())
    INDEX_DIR.mkdir(exist_ok=True)
    vs.save_local(str(INDEX_DIR))

    # 额外存一份纯文本块清单：BM25 需要原文和分词，FAISS 里取不出来
    chunks = [
        {
            "idx": d.metadata["idx"],
            "text": d.page_content,
            "source": d.metadata["source"],
            "chunk": d.metadata["chunk"],
        }
        for d in documents
    ]
    (INDEX_DIR / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    global _vectorstore
    _vectorstore = vs
    print(f"[RAG] 索引已保存到 {INDEX_DIR}（含 chunks.json）")
    return True


def get_vectorstore():
    """加载已建好的索引（不存在就提示先建库）"""
    global _vectorstore
    if _vectorstore is None:
        if not (INDEX_DIR / "index.faiss").exists():
            raise FileNotFoundError("向量库不存在，请先运行：python build_index.py")
        _vectorstore = FAISS.load_local(
            str(INDEX_DIR),
            get_embeddings(),
            allow_dangerous_deserialization=True,  # pickle 反序列化开关，本地索引可放心开
        )
    return _vectorstore


@tool
def search_knowledge(query: str) -> str:
    """在本地知识库中检索资料。当用户询问知识库内的专业知识、文档内容时使用。
    输入一个完整的检索问题，例如 'RAG 的切块策略怎么选'。"""
    # 延迟导入：retriever 反过来依赖本模块，放函数里避免循环导入
    from retriever import get_retriever

    try:
        # 召回 10 条候选 → 重排序精排 → 取前 3 条喂给模型
        results = get_retriever().search(query, k=3, mode="hybrid", rerank=True)
    except FileNotFoundError as e:
        return str(e)
    except Exception as e:
        return f"检索失败：{type(e).__name__}: {e}"

    if not results:
        return "知识库里没有找到相关内容。"

    parts = [f"[{r['source']}]\n{r['text']}" for r in results]
    return "\n\n---\n\n".join(parts)
