"""
融合权重扫描
=============
混合检索里"向量该占多少分量"是个超参数。与其拍脑袋，不如直接扫一遍看数据。

做法：固定 BM25 权重为 1.0，让向量权重从 0 到 1.5 取一串值，
每个值都跑完整的 22 题评测，输出 Recall@1 和 MRR@3。

向量权重为 0 就等价于"只用 BM25"，可以当作基准线对照。

用法：
    python eval/tune_weight.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import retriever as R  # noqa: E402
from eval_retrieval import evaluate, load_items  # noqa: E402

WEIGHTS = [0.0, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.2, 1.5]


def main():
    items = load_items()
    print(f"评测集：{len(items)} 题，语料块数：{len(R.get_retriever().chunks)}\n")
    print("| 向量权重 | BM25权重 | Recall@1 | Recall@3 | MRR@3 |")
    print("|---|---|---|---|---|")
    best = None
    for w in WEIGHTS:
        R.VECTOR_WEIGHT = w
        R.BM25_WEIGHT = 1.0
        s = evaluate({"mode": "hybrid", "rerank": False, "rewrite": False}, items)
        print(f"| {w} | 1.0 | {s['recall1']:.1%} | {s['recall3']:.1%} | {s['mrr']:.3f} |")
        if best is None or s["mrr"] > best[1]:
            best = (w, s["mrr"], s["recall1"])
    print(f"\nMRR 最优：向量权重 {best[0]}（MRR {best[1]:.3f}，Recall@1 {best[2]:.1%}）")


if __name__ == "__main__":
    main()
