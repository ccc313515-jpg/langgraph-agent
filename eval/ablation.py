"""
消融实验：重排序在不同召回质量下的作用
========================================
问题：加了 Cross-Encoder 重排序，指标只从 0.970 提到 0.977，值不值这 1.1 GB？

答案取决于召回阶段。重排序**只能在候选池里重新排序，没法找回没被召回的片段**，
所以它的收益取决于"召回还有多少漏网的"。

这张表就是证据：同一层重排序，接在强召回后面只能微调顺序，
接在弱召回后面能把 Recall@1 从 81.8% 拉到 95.5%。

用法：
    python eval/ablation.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_retrieval import K, first_hit_rank, get_retriever, load_items  # noqa: E402

CONFIGS = [
    ("纯向量 top-3（无重排）", "vector", False, 3),
    ("纯向量 召回10 + 重排序", "vector", True, 10),
    ("纯 BM25 top-3（无重排）", "bm25", False, 3),
    ("纯 BM25 召回10 + 重排序", "bm25", True, 10),
    ("混合 top-3（无重排）", "hybrid", False, 3),
    ("混合 召回10 + 重排序", "hybrid", True, 10),
]


def run(retriever, items, mode, rerank, pool):
    ranks = []
    for it in items:
        res = retriever.search(it["q"], k=K, mode=mode, rerank=rerank, pool=pool)
        ranks.append(first_hit_rank(res, it["gold"]))
    n = len(ranks) or 1
    return (
        sum(1 for x in ranks if x == 1) / n,
        sum(1 for x in ranks if x) / n,
        sum((1 / x if x else 0.0) for x in ranks) / n,
    )


def main():
    items = load_items()
    retriever = get_retriever()
    print(f"评测集：{len(items)} 题，语料块数：{len(retriever.chunks)}，K={K}\n")
    print("| 配置 | Recall@1 | Recall@3 | MRR@3 |")
    print("|---|---|---|---|")
    for label, mode, rerank, pool in CONFIGS:
        if rerank:
            print(f"正在跑「{label}」...")
        r1, r3, mrr = run(retriever, items, mode, rerank, pool)
        print(f"| {label} | {r1:.1%} | {r3:.1%} | {mrr:.3f} |")


if __name__ == "__main__":
    main()
