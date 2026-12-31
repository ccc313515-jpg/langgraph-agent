"""
混合检索器：向量检索 + 关键词检索 + RRF 融合
==============================================
为什么需要这个？
- 纯向量检索：懂语义，用户问"程序崩了"也能召回讲"报错"的段落；
  但对专有名词、缩写、数字、版本号不敏感，容易召回"语义相近但答非所问"的内容。
- 纯关键词检索（BM25）：字面精确，专有名词和编号特别准；
  但换个说法就搜不到。

两者召回的结果往往互补，所以工业界常用"混合检索"：两路都查，再融合排序。
融合算法用 RRF（Reciprocal Rank Fusion），不需要把两边的分数调到同一量纲，
只看排名：

    score(d) = Σ  1 / (k + rank_i(d))

k 一般取 60。一个文档在两路里排名都靠前，融合分数就高。
"""

import json

import jieba
from rank_bm25 import BM25Okapi

from rag_tool import INDEX_DIR, get_vectorstore

# RRF 的平滑常数，论文里的经验值
RRF_K = 60

# 每一路先各取多少个候选，再融合
DEFAULT_POOL = 10

# 融合权重：不是拍脑袋定的，是用 eval/tune_weight.py 在本语料上扫出来的。
# 本知识库是术语密集的中文技术笔记，BM25 更强，所以向量降权；
# 0.7 是 61 题评测集上的峰值（0.5 略低、1.0 掉下来），31 题、22 题时同样是峰值。
VECTOR_WEIGHT = 0.7
BM25_WEIGHT = 1.0


def tokenize(text: str):
    """中文分词。BM25 是词袋模型，必须先把句子切成词。"""
    return [t.strip() for t in jieba.lcut(text) if t.strip()]


class HybridRetriever:
    """同时维护 FAISS 向量索引和 BM25 倒排索引，按需选择检索方式。"""

    def __init__(self):
        self.chunks = self._load_chunks()
        self.parents = self._load_parents()
        self.corpus_tokens = [tokenize(c["text"]) for c in self.chunks]
        # BM25Okapi 需要整个语料库的统计信息（文档频率、平均长度）
        self.bm25 = BM25Okapi(self.corpus_tokens) if self.corpus_tokens else None
        self._vectorstore = None

    # ---------- 资源加载 ----------

    def _load_chunks(self):
        path = INDEX_DIR / "chunks.json"
        if not path.exists():
            raise FileNotFoundError("缺少 chunks.json，请先重新运行：python build_index.py")
        return json.loads(path.read_text(encoding="utf-8"))

    def _load_parents(self):
        """父块清单（整节）。没有就退化成只用子块，不影响检索。"""
        path = INDEX_DIR / "parents.json"
        if not path.exists():
            return []
        return json.loads(path.read_text(encoding="utf-8"))

    @property
    def vectorstore(self):
        if self._vectorstore is None:
            self._vectorstore = get_vectorstore()
        return self._vectorstore

    # ---------- 两路召回 ----------

    def _vector_rank(self, query: str, pool: int):
        """向量召回，返回按相似度排序的块编号列表。

        注意：BGE 的检索指令前缀已经由 rag_tool 里的嵌入模型统一加在 query 侧，
        这里必须传原始 query，否则前缀会被拼接两次。
        """
        docs = self.vectorstore.similarity_search(query, k=pool)
        return [d.metadata["idx"] for d in docs if "idx" in d.metadata]

    def _bm25_rank(self, query: str, pool: int):
        """关键词召回，返回按 BM25 分数排序的块编号列表"""
        if self.bm25 is None:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        # 分数为 0 说明一个词都没命中，直接丢掉，避免污染融合结果
        return [self.chunks[i]["idx"] for i in order[:pool] if scores[i] > 0]

    # ---------- 融合 ----------

    @staticmethod
    def _rrf_fuse(rank_lists, weights=None, k: int = RRF_K):
        """把多路排名列表融合成一个有序列表。

        weights 允许给每一路不同的权重。等权（全 1.0）是论文原版，
        但当某一路在本语料上明显更弱时，等权会让它把好结果往下拉，
        所以这里把权重开放出来，靠评测集扫出合适的值。
        """
        if weights is None:
            weights = [1.0] * len(rank_lists)
        scores = {}
        for ranked, weight in zip(rank_lists, weights):
            for rank, idx in enumerate(ranked, start=1):
                scores[idx] = scores.get(idx, 0.0) + weight / (k + rank)
        return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)

    def search(
        self,
        query: str,
        k: int = 3,
        mode: str = "hybrid",
        pool: int = DEFAULT_POOL,
        rerank: bool = False,
        parent_context: bool = False,
    ):
        """检索入口。

        mode:
          - "vector" 只用向量检索（对照组）
          - "bm25"   只用关键词检索（对照组）
          - "hybrid" 两路召回 + 加权 RRF 融合（默认）
        rerank:
          是否在召回之后再用 Cross-Encoder 精排一次（两段式：召回 → 重排序）
        parent_context:
          是否把命中的子块回溯成父块（整节）再返回，用于给模型更完整的上下文
        返回：[{idx, text, source, chunk, score[, rerank_score][, parent, child_text]}, ...]
        """
        if mode == "vector":
            fused = [(idx, 0.0) for idx in self._vector_rank(query, pool)]
        elif mode == "bm25":
            fused = [(idx, 0.0) for idx in self._bm25_rank(query, pool)]
        elif mode == "hybrid":
            fused = self._rrf_fuse(
                [self._vector_rank(query, pool), self._bm25_rank(query, pool)],
                weights=[VECTOR_WEIGHT, BM25_WEIGHT],
            )
        else:
            raise ValueError(f"未知检索模式：{mode}")

        by_idx = {c["idx"]: c for c in self.chunks}
        results = []
        for idx, score in fused:
            chunk = by_idx.get(idx)
            if chunk is None:
                continue
            results.append(
                {
                    "idx": idx,
                    "text": chunk["text"],
                    "source": chunk["source"],
                    "chunk": chunk["chunk"],
                    "parent": chunk.get("parent"),
                    "score": round(score, 4),
                }
            )

        # 回溯父块会把同一节的多个子块合并成一个，候选池要放大，否则会不够 k 条
        candidate_n = pool if parent_context else k
        if rerank:
            # 延迟导入：reranker 只在这里用到，没必要一上来就加载 1.1GB 模型
            from reranker import rerank as rerank_chunks

            picked = rerank_chunks(query, results, top_n=candidate_n)
        else:
            picked = results[:candidate_n]

        if parent_context and self.parents:
            return self._attach_parent(picked, k)
        return picked[:k]

    def _attach_parent(self, results, k: int):
        """把命中的子块回溯成它所在的父块（整节），同一节只保留一次。

        子块负责"找得准"，父块负责"给得全"：模型拿到一整节，
        才不会出现"答了是什么、接不上怎么解决"的断章。
        """
        by_idx = {p["idx"]: p for p in self.parents}
        out, seen = [], set()
        for r in results:
            pid = r.get("parent")
            if pid is None or pid in seen:
                continue
            parent = by_idx.get(pid)
            if parent is None:
                continue
            seen.add(pid)
            out.append(
                {
                    **r,
                    "text": parent["text"],
                    "parent": pid,
                    "child_text": r["text"],
                }
            )
            if len(out) >= k:
                break
        return out or results


_retriever = None


def get_retriever() -> HybridRetriever:
    """单例：BM25 索引只构建一次，避免每次检索都重新统计"""
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever()
    return _retriever
