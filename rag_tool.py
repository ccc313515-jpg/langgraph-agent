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
import re

# BGE 模型从 HuggingFace 下载，国内直连很慢，走镜像站（必须在导入前设置）
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from pathlib import Path

from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

BASE_DIR = Path(__file__).parent
# 知识库目录和索引目录都可以用环境变量换掉，
# 这样同一套代码可以挂不同的语料（技术笔记 / 求职资料），互不干扰
DOCS_DIR = Path(os.getenv("DOCS_DIR", str(BASE_DIR / "docs")))
INDEX_DIR = Path(os.getenv("INDEX_DIR", str(BASE_DIR / "vectorstore")))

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

# 子块参数：检索的最小单位。父块不切，直接就一整节
CHILD_SIZE = 250
CHILD_OVERLAP = 50

# 重排序默认关闭：改写之后它测不出增益，还多占 1.1GB 显存和约 1 秒延迟。
# 关掉改写（REWRITE=0）省钱时，建议同时打开重排序（RERANK=1），两者是替代关系。
RERANK_ENABLED = os.getenv("RERANK", "0") not in ("0", "false", "False")

# 查询改写默认开启；设 REWRITE=0 关掉（会省一次 LLM 调用）
REWRITE_ENABLED = os.getenv("REWRITE", "1") not in ("0", "false", "False")

# 分层索引默认关闭：本语料每节只有三四百字，父块≈子块，实测指标不变、上下文多 13%。长文档场景设 PARENT=1 打开
PARENT_CONTEXT_ENABLED = os.getenv("PARENT", "0") not in ("0", "false", "False")

# Markdown 标题行，例如 "## 3. 缓存雪崩"
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")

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
    """读取知识库目录下所有 txt / md / pdf，返回 [(文本, 来源), ...]"""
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


def list_docs():
    """列出知识库里有哪几份文档，返回 [(相对路径, 字节数), ...]"""
    if not DOCS_DIR.exists():
        return []
    out = []
    for p in sorted(DOCS_DIR.rglob("*")):
        if p.is_file() and p.suffix.lower() in (".txt", ".md", ".pdf"):
            try:
                out.append((str(p.relative_to(DOCS_DIR)), p.stat().st_size))
            except Exception:
                continue
    return out


def read_doc(name: str):
    """按文件名读一份文档的完整原文，返回 (文本, 实际文件名)。

    只按文件名匹配（支持部分匹配），不接受路径，避免越界读到知识库外面的文件。
    """
    if not DOCS_DIR.exists():
        raise FileNotFoundError(f"知识库目录不存在：{DOCS_DIR}")

    needle = (name or "").strip().lower()
    if not needle:
        raise ValueError("请提供文件名")

    target = None
    for p in sorted(DOCS_DIR.rglob("*")):
        if p.is_file() and p.suffix.lower() in (".txt", ".md", ".pdf"):
            fname = p.name.lower()
            if fname == needle or needle in fname:
                target = p
                break
    if target is None:
        raise FileNotFoundError(f"知识库里没有找到「{name}」")

    if target.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(target))
        text = "\n".join((page.extract_text() or "") for page in reader.pages)
    else:
        text = target.read_text(encoding="utf-8", errors="ignore")
    return text, target.name


def _markdown_sections(text: str):
    """把 markdown 拆成 [(标题路径, 正文), ...]

    标题路径是当前所在的各级小标题，例如 ["Redis 缓存设计与常见问题", "3. 缓存雪崩"]。
    """
    sections = []
    stack = []  # [(层级, 标题), ...]
    body = []

    def flush():
        content = "\n".join(body).strip()
        if content:
            sections.append(([t for _, t in stack], content))

    for line in text.splitlines():
        m = _HEADING_RE.match(line)
        if m:
            flush()
            body = []
            level = len(m.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, m.group(2).strip()))
        else:
            body.append(line)
    flush()

    if not sections and text.strip():
        sections.append(([], text.strip()))
    return sections


def build_units(text, source, child_splitter):
    """把一个文档拆成 [(父块文本, 章节名, [子块文本, ...]), ...]

    分层索引的两级：
    - 父块 = 一整节（含标题前缀），用来喂给模型，保证上下文完整；
    - 子块 = 节内按段落再切（约 250 字），用来做检索，保证定位精准。

    为什么要分两级：整节去检索太粗（一节里可能只有一句话在回答问题），
    段落去检索又太碎（答完"是什么"接不上"怎么解决"）。
    所以用子块定位，再把它所在的父块交给模型。
    """
    stem = Path(source).stem
    units = []
    for heading_path, body in _markdown_sections(text):
        # 只保留最后两级标题，避免前缀喧宾夺主
        titles = heading_path[-2:] if len(heading_path) > 2 else list(heading_path)
        # 一级标题常和文件名重复，去个重
        if titles and titles[0].replace(" ", "") == stem.replace(" ", ""):
            titles = titles[1:]

        header = " > ".join([stem] + titles)
        section = titles[-1] if titles else ""
        prefix = f"【{header}】\n"

        parent_text = prefix + body
        children = [prefix + piece for piece in child_splitter.split_text(body)]
        units.append((parent_text, section, children))
    return units


def build_index():
    """建索引：读文档 -> 按标题切节（父块）-> 节内切段（子块）-> 向量化 -> 存盘"""
    from langchain_core.documents import Document
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    print(f"[RAG] 扫描目录 {DOCS_DIR}")
    items = load_documents()
    if not items:
        print("[RAG] docs/ 里没找到可用的文档（支持 .txt / .md / .pdf）")
        return False

    # 中文友好的切分符号，优先按段落切，其次按句号切
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHILD_SIZE,
        chunk_overlap=CHILD_OVERLAP,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
    )

    parents = []
    documents = []
    for text, source in items:
        for parent_text, section, children in build_units(
            text, source, child_splitter
        ):
            parent_idx = len(parents)
            parents.append(
                {
                    "idx": parent_idx,
                    "text": parent_text,
                    "source": source,
                    "section": section,
                }
            )
            for child in children:
                documents.append(
                    Document(
                        page_content=child,
                        # idx 是子块的全局编号，用于向量结果和 BM25 结果对齐
                        # parent 指向父块编号，检索命中后据此回溯完整小节
                        metadata={
                            "source": source,
                            "chunk": len(documents) + 1,
                            "idx": len(documents),
                            "section": section,
                            "parent": parent_idx,
                        },
                    )
                )

    print(
        f"[RAG] 读到 {len(items)} 段原始内容，"
        f"切成 {len(parents)} 个小节、{len(documents)} 个子块"
    )

    vs = FAISS.from_documents(documents, get_embeddings())
    INDEX_DIR.mkdir(exist_ok=True)
    vs.save_local(str(INDEX_DIR))

    # 子块清单：BM25 需要原文和分词，FAISS 里取不出来
    chunks = [
        {
            "idx": d.metadata["idx"],
            "text": d.page_content,
            "source": d.metadata["source"],
            "chunk": d.metadata["chunk"],
            "section": d.metadata.get("section", ""),
            "parent": d.metadata.get("parent"),
        }
        for d in documents
    ]
    (INDEX_DIR / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    # 父块清单：检索命中子块后，用它回溯完整小节
    (INDEX_DIR / "parents.json").write_text(
        json.dumps(parents, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    global _vectorstore
    _vectorstore = vs
    print(f"[RAG] 索引已保存到 {INDEX_DIR}（含 chunks.json / parents.json）")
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
        # 第一步：把口语问题改写成检索友好的说法（失败则用原问题）
        search_query = query
        if REWRITE_ENABLED:
            from query_rewriter import rewrite

            search_query = rewrite(query)

        # 第二步：召回 10 条候选 → 重排序精排 → 取前 3 条
        # 第三步：把子块回溯成父块（整节），给模型更完整的上下文
        results = get_retriever().search(
            search_query,
            k=3,
            mode="hybrid",
            rerank=RERANK_ENABLED,
            parent_context=PARENT_CONTEXT_ENABLED,
        )
    except FileNotFoundError as e:
        return str(e)
    except Exception as e:
        return f"检索失败：{type(e).__name__}: {e}"

    if not results:
        return "知识库里没有找到相关内容。"

    parts = [f"[{r['source']}]\n{r['text']}" for r in results]
    return "\n\n---\n\n".join(parts)
