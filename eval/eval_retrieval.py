"""
检索效果评测
==============
对比三种检索方式在同一套问题上的命中情况：

    vector  只用 BGE 向量检索
    bm25    只用关键词检索
    hybrid  两路召回 + RRF 融合（项目默认）

指标定义（K=3）：
- Recall@1：排第一的块就命中正确答案的比例
- Recall@3：前三个块里有正确答案的比例
- MRR@3   ：第一个正确结果排名的倒数均值，越接近 1 越好

判定"命中"的方式：某个块的原文里出现了该题的 gold 关键词。
这是检索层面的评测，不调用大模型，因此结果可复现、零成本。

用法：
    python eval/eval_retrieval.py
    python eval/eval_retrieval.py --save      # 同时把结果写成 markdown
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from retriever import get_retriever  # noqa: E402

K = 3
MODES = [("vector", "纯向量"), ("bm25", "纯关键词"), ("hybrid", "混合(RRF)")]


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


def evaluate(mode: str, items):
    retriever = get_retriever()
    details = []
    for it in items:
        results = retriever.search(it["q"], k=K, mode=mode)
        details.append((it, first_hit_rank(results, it["gold"])))

    n = len(details) or 1
    recall1 = sum(1 for _, r in details if r == 1) / n
    recall3 = sum(1 for _, r in details if r) / n
    mrr = sum((1 / r if r else 0.0) for _, r in details) / n
    return {"recall1": recall1, "recall3": recall3, "mrr": mrr, "details": details}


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


def main():
    items = load_items()
    print(f"评测集：{len(items)} 题，语料块数：{len(get_retriever().chunks)}，K={K}\n")

    summary = {}
    for mode, label in MODES:
        summary[mode] = evaluate(mode, items)

    print("| 检索方式 | Recall@1 | Recall@3 | MRR@3 |")
    print("|---|---|---|---|")
    for mode, label in MODES:
        s = summary[mode]
        print(f"| {label} | {s['recall1']:.1%} | {s['recall3']:.1%} | {s['mrr']:.3f} |")

    print("\n按问题类型拆分（Recall@3 / MRR@3）：")
    print("\n| 检索方式 | 关键词型 | 改写型 |")
    print("|---|---|---|")
    for mode, label in MODES:
        term = by_kind(summary[mode]["details"], "term")
        para = by_kind(summary[mode]["details"], "paraphrase")
        fmt = lambda d: f"{d['recall3']:.0%} / {d['mrr']:.2f}" if d else "-"
        print(f"| {label} | {fmt(term)} | {fmt(para)} |")

    print("\n逐题明细（混合检索）：")
    print("\n| 问题 | 类型 | 命中排名 |")
    print("|---|---|---|")
    for it, rank in summary["hybrid"]["details"]:
        kind = "关键词" if it["kind"] == "term" else "改写"
        print(f"| {it['q']} | {kind} | {rank if rank else '未命中'} |")

    if "--save" in sys.argv:
        out = Path(__file__).parent / "result.md"
        lines = [f"# 检索评测结果\n", f"- 评测集：{len(items)} 题", f"- 语料：{len(get_retriever().chunks)} 个块", f"- K = {K}\n"]
        lines.append("| 检索方式 | Recall@1 | Recall@3 | MRR@3 |")
        lines.append("|---|---|---|---|")
        for mode, label in MODES:
            s = summary[mode]
            lines.append(f"| {label} | {s['recall1']:.1%} | {s['recall3']:.1%} | {s['mrr']:.3f} |")
        lines.append("\n| 检索方式 | 关键词型 Recall@3 / MRR | 改写型 Recall@3 / MRR |")
        lines.append("|---|---|---|")
        for mode, label in MODES:
            term = by_kind(summary[mode]["details"], "term")
            para = by_kind(summary[mode]["details"], "paraphrase")
            fmt = lambda d: f"{d['recall3']:.0%} / {d['mrr']:.2f}" if d else "-"
            lines.append(f"| {label} | {fmt(term)} | {fmt(para)} |")
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\n已保存到 {out}")


if __name__ == "__main__":
    main()
