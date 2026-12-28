"""
查询改写（Query Rewriting）
============================
为什么需要：用户的问法和文档的写法经常对不上。

    用户问：大量缓存同时失效怎么办
    文档写：缓存雪崩指大量 key 在同一时刻集中过期

两边只有"大量""失效/过期"沾边，BM25 打不中，向量也容易被"缓存击穿"那一节吸走。
改写的作用是先把口语问题翻译成"检索友好的说法"，再去召回：

    改写后：缓存雪崩 大量key同时过期

这不是"换个说法"这么简单，它把**用户语言**桥接到**文档语言**，
本质上是用一次廉价的 LLM 调用，换取召回阶段更高的命中率。

代价：
- 每次检索多一次 LLM 调用（约 0.5 秒、几百 token）；
- 改写错了会带偏召回，所以改写失败必须原样返回原问题，不能丢。
"""

import json
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# 改写结果缓存：评测要重复跑，缓存下来既省钱又能保证结果可复现
CACHE_PATH = Path(__file__).parent / "eval" / "rewrite_cache.json"

SYSTEM_PROMPT = """你是检索查询改写器，服务于一个中文个人知识库。

把用户的口语化提问改写成适合关键词检索的查询。规则：
1. 补齐专业术语：用户说"查得慢"可能是"索引失效/慢查询"，说"记不住上文"可能是"多轮记忆/checkpointer"。
2. 保留原文里的专有名词、缩写、数字，不要翻译成中文。
3. 输出用空格分隔的关键词或短语，总长不超过 30 个字。
4. 只输出改写后的查询本身，不要解释、不要回答、不要加引号或标点。
5. 如果原问题已经很专业，就原样输出。"""


def _system_prompt() -> str:
    """按当前知识库的文档名补一句领域提示。

    改写器需要知道"这个库在讲什么"才能把口语翻对：库里是技术笔记时
    "记不住上文"要改成"多轮记忆"，换成了求职资料就该改成"项目经历 面试 自我介绍"。
    提示词跟着 DOCS_DIR 里的文档名走，换语料不用改代码。
    """
    try:
        from rag_tool import DOCS_DIR

        if DOCS_DIR.exists():
            names = [
                p.name for p in sorted(DOCS_DIR.iterdir())
                if p.is_file() and p.suffix.lower() in (".md", ".txt", ".pdf")
            ]
            if names:
                return (
                    SYSTEM_PROMPT
                    + "\n\n当前知识库的文档有（据此判断领域）："
                    + "、".join(names[:10])
                )
        return SYSTEM_PROMPT
    except Exception:
        return SYSTEM_PROMPT

_llm = None
_cache = None


def _get_llm():
    global _llm
    if _llm is None:
        from langchain_openai import ChatOpenAI

        _llm = ChatOpenAI(
            model=os.getenv("MODEL_NAME", "deepseek-chat"),
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            base_url=os.getenv("BASE_URL", "https://api.deepseek.com/v1"),
            temperature=0,  # 改写要稳定，不要发挥
            max_tokens=64,  # 输出很短，限制长度也能省钱
            timeout=20,
            max_retries=1,
        )
    return _llm


def _load_cache():
    global _cache
    if _cache is None:
        if CACHE_PATH.exists():
            try:
                _cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
            except Exception:
                _cache = {}
        else:
            _cache = {}
    return _cache


def save_cache():
    """把缓存落盘。评测跑完后调用一次，结果就能被别人复现。"""
    if _cache:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        CACHE_PATH.write_text(
            json.dumps(_cache, ensure_ascii=False, indent=1), encoding="utf-8"
        )


def rewrite(query: str, use_cache: bool = True) -> str:
    """把口语化提问改写成检索友好的查询。

    任何异常都原样返回原问题——改写是加分项，不能让主流程失败。
    """
    query = (query or "").strip()
    if not query:
        return query

    cache = _load_cache()
    if use_cache and query in cache:
        return cache[query]

    try:
        resp = _get_llm().invoke(
            [("system", _system_prompt()), ("user", query)]
        )
        out = (resp.content or "").strip().strip('"').strip("'")
        # 改写结果异常（空、过长、像一段解释）就放弃
        if not out or len(out) > 60 or "\n" in out:
            return query
    except Exception as e:
        print(f"[Rewrite] 改写失败，用原问题检索：{type(e).__name__} {e}")
        return query

    cache[query] = out
    return out
