"""
检索效果评测
==============
对比六种检索配置在同一套问题上的命中情况：

    1. vector                纯向量
    2. bm25                  纯关键词
    3. hybrid                两路召回 + 加权 RRF
    4. hybrid + rerank       混合召回后 Cross-Encoder 精排
    5. hybrid + rewrite      先改写查询再混合召回
    6. hybrid + rewrite + rerank   全套

指标定义（K=3）：
- Recall@1：排第一的块就命中正确答案的比例
- Recall@3：前三个块里有正确答案的比例
- MRR@3   ：第一个正确结果排名的倒数均值，越接近 1 越好

判定"命中"的方式：某个块的原文里出现了该题的 gold 关键词。
这是检索层面的评测，不调用大模型生成答案（改写模式会调用改写模型）。

改写结果会缓存到 eval/rewrite_cache.json，重复跑不再花钱，结果也可复现。

用法：
    python eval/eval_retrieval.py
    python eval/eval_retrieval.py --save      # 同时把结果写成 markdown
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from query_rewriter import rewrite, save_cache  # noqa: E402
from retriever import get_retriever  # noqa: E402

K = 3

# 每一行是一种配置
MODES = [
    {"mode": "vector", "rerank": False, "rewrite": False, "parent": False, "label": "纯向量"},
    {"mode": "bm25", "rerank": False, "rewrite": False, "parent": False, "label": "纯关键词"},
    {"mode": "hybrid", "rerank": False, "rewrite": False, "parent": False, "label": "混合(RRF)"},
    {"mode": "hybrid", "rerank": True, "rewrite": False, "parent": False, "label": "混合 + 重排序"},
    {"mode": "hybrid", "rerank": False, "rewrite": True, "parent": False, "label": "混合 + 改写"},
    {"mode": "hybrid", "rerank": True, "rewrite": True, "parent": False, "label": "混合 + 改写 + 重排"},
    {"mode": "hybrid", "rerank": False, "rewrite": True, "parent": True, "label": "混合 + 改写 + 父块（分层）"},
]


def load_items():
    path = Path(__file__).parent / "questions.jsonl"
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            items.append(json.loads(line))
    return items


def first_hit_rank(results, gold: str):
    """返回第一个包含 gold 关键词的块的排名（从 1 开始），没命中返回 None"""
    needle = gold.lower()
    for rank, r in enumerate(results, start=1):
        if needle in r["text"].lower():
            return rank
    return None


def evaluate(cfg, items):
    retriever = get_retriever()
    details = []
    for it in items:
        q = rewrite(it["q"]) if cfg["rewrite"] else it["q"]
        results = retriever.search(
            q,
            k=K,
            mode=cfg["mode"],
            rerank=cfg["rerank"],
            parent_context=cfg.get("parent", False),
        )
        details.append(
            (
                it,
                first_hit_rank(results, it["gold"]),
                sum(len(r["text"]) for r in results),
            )
        )

    n = len(details) or 1
    return {
        "recall1": sum(1 for _, r, _ in details if r == 1) / n,
        "recall3": sum(1 for _, r, _ in details if r) / n,
        "mrr": sum((1 / r if r else 0.0) for _, r, _ in details) / n,
        "avg_chars": sum(c for _, _, c in details) / n,
        "details": [(it, r) for it, r, _ in details],
    }


def by_kind(details, kind: str):
    subset = [(it, r) for it, r in details if it.get("kind") == kind]
    if not subset:
        return None
    n = len(subset)
    return {
        "n": n,
        "recall3": sum(1 for _, r in subset if r) / n,
        "mrr": sum((1 / r if r else 0.0) for _, r in subset) / n,
    }


def fmt_kind(d):
    return f"{d['recall3']:.0%} / {d['mrr']:.2f}" if d else "-"


def summary_rows(summary):
    return [
        f"| {cfg['label']} | {summary[cfg['label']]['recall1']:.1%} "
        f"| {summary[cfg['label']]['recall3']:.1%} | {summary[cfg['label']]['mrr']:.3f} "
        f"| {summary[cfg['label']]['avg_chars']:.0f} |"
        for cfg in MODES
    ]


def kind_rows(summary):
    rows = []
    for cfg in MODES:
        term = by_kind(summary[cfg["label"]]["details"], "term")
        para = by_kind(summary[cfg["label"]]["details"], "paraphrase")
        rows.append(f"| {cfg['label']} | {fmt_kind(term)} | {fmt_kind(para)} |")
    return rows


def main():
    items = load_items()
    print(f"评测集：{len(items)} 题，语料块数：{len(get_retriever().chunks)}，K={K}\n")

    summary = {}
    for cfg in MODES:
        if cfg["rewrite"] or cfg["rerank"]:
            print(f"正在评测「{cfg['label']}」...")
        summary[cfg["label"]] = evaluate(cfg, items)
    save_cache()

    print("\n| 检索方式 | Recall@1 | Recall@3 | MRR@3 | 平均上下文(字) |")
    print("|---|---|---|---|---|")
    for row in summary_rows(summary):
        print(row)

    print("\n按问题类型拆分（Recall@3 / MRR@3）：")
    print("\n| 检索方式 | 关键词型 | 改写型 |")
    print("|---|---|---|")
    for row in kind_rows(summary):
        print(row)

    best = max(MODES, key=lambda c: summary[c["label"]]["mrr"])["label"]
    print(f"\n逐题明细（{best}）：")
    print("\n| 问题 | 类型 | 命中排名 |")
    print("|---|---|---|")
    for it, rank in summary[best]["details"]:
        kind = "关键词" if it["kind"] == "term" else "改写"
        print(f"| {it['q']} | {kind} | {rank if rank else '未命中'} |")

    if "--save" in sys.argv:
        out = Path(__file__).parent / "result.md"
        lines = [
            "# 检索评测结果\n",
            f"- 评测集：{len(items)} 题",
            f"- 语料：{len(get_retriever().chunks)} 个块",
            f"- K = {K}\n",
            "| 检索方式 | Recall@1 | Recall@3 | MRR@3 | 平均上下文(字) |",
            "|---|---|---|---|---|",
        ]
        lines += summary_rows(summary)
        lines += [
            "\n| 检索方式 | 关键词型 Recall@3 / MRR | 改写型 Recall@3 / MRR |",
            "|---|---|---|",
        ]
        lines += kind_rows(summary)
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\n已保存到 {out}")


if __name__ == "__main__":
    main()
