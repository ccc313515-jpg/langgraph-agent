"""
重排序（Cross-Encoder Rerank）
================================
为什么召回之后还要再排一次？

向量检索和 BM25 都是"双塔"式的：问题和文档各自独立编码，再算相似度。
好处是快，几百万条也能秒查；代价是**问题和文档从来没有放在一起看过**，
只能比较两个向量的方向，细粒度的相关性判断不了。

Cross-Encoder 反过来：把「问题 + 候选片段」拼成一个输入，一起送进模型，
让它直接打一个相关性分数。因为注意力能同时看到问题和片段，
判断准得多；代价是慢——每对候选都要跑一次前向，不可能对全库做。

所以工业界标准做法是两段式：

    召回（粗排，快、覆盖广）→ 重排序（精排，准、只看前几条）

本模块负责第二段：拿混合检索召回的前 N 条，重新打分，取前 k 条。

用到的模型：BAAI/bge-reranker-base，约 1.1 GB，CPU 上给 10 条候选打分约 1 秒。
"""

from pathlib import Path

MODEL_DIR = Path(__file__).parent / "models" / "bge-reranker-base"
MODEL_NAME = "BAAI/bge-reranker-base"

_model = None
_load_failed = False


def _model_ref() -> str:
    """本地有模型就用本地，没有才回退到线上名字"""
    if MODEL_DIR.exists() and (MODEL_DIR / "model.safetensors").exists():
        return str(MODEL_DIR)
    return MODEL_NAME


def get_reranker():
    """懒加载。模型很大（1.1 GB），只有真正用到时才读进内存。"""
    global _model, _load_failed
    if _model is not None or _load_failed:
        return _model
    try:
        from sentence_transformers import CrossEncoder

        ref = _model_ref()
        print(f"[Rerank] 加载重排序模型 {ref} ...")
        # max_length=512 和切块长度匹配，超长部分截断即可
        _model = CrossEncoder(ref, max_length=512)
        print("[Rerank] 模型加载完成")
    except Exception as e:  # 模型没下载 / 依赖缺失，都不应该让主流程崩掉
        print(f"[Rerank] 加载失败，将跳过重排序：{type(e).__name__} {e}")
        _load_failed = True
    return _model


def rerank(query: str, candidates, top_n: int = 3):
    """给候选片段重新打分并排序。

    candidates: [{"idx":..., "text":..., ...}, ...]，来自混合检索
    返回：新的列表，每条多一个 rerank_score 字段。
          模型不可用时原样返回前 top_n 条，保证功能降级而不是报错。
    """
    if not candidates:
        return []

    model = get_reranker()
    if model is None:
        return candidates[:top_n]

    pairs = [(query, c["text"]) for c in candidates]
    try:
        scores = model.predict(pairs)
    except Exception as e:
        print(f"[Rerank] 打分失败，跳过重排序：{type(e).__name__} {e}")
        return candidates[:top_n]

    ranked = sorted(
        zip(candidates, scores), key=lambda pair: float(pair[1]), reverse=True
    )
    out = []
    for chunk, score in ranked[:top_n]:
        item = dict(chunk)
        item["rerank_score"] = round(float(score), 4)
        out.append(item)
    return out
