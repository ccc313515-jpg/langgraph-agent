# -*- coding: utf-8 -*-
"""混合检索的纯逻辑测试：分词、RRF 融合、父块回溯"""
from retriever import HybridRetriever, tokenize


def test_tokenize_drops_blank_tokens():
    tokens = tokenize("缓存 雪崩")
    assert all(t.strip() for t in tokens)
    assert "缓存" in tokens


def test_rrf_prefers_doc_hit_by_both_lists():
    fused = HybridRetriever._rrf_fuse([[1, 2], [2, 3]])
    order = [idx for idx, _ in fused]
    assert order[0] == 2  # 两路都排第 2 的文档应当第一


def test_rrf_weights_can_change_order():
    equal = [idx for idx, _ in HybridRetriever._rrf_fuse([[1, 2], [2, 3]])]
    weighted = [
        idx for idx, _ in HybridRetriever._rrf_fuse([[1, 2], [2, 3]], weights=[0.7, 1.0])
    ]
    assert equal == [2, 1, 3]
    assert weighted == [2, 3, 1]


def test_rrf_scores_decay_with_rank():
    fused = HybridRetriever._rrf_fuse([[7, 8, 9]])
    scores = [s for _, s in fused]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] > scores[-1]


def test_attach_parent_dedups_same_section():
    r = HybridRetriever.__new__(HybridRetriever)  # 不走 __init__，避免加载索引和模型
    r.parents = [{"idx": 10, "text": "父块一"}, {"idx": 11, "text": "父块二"}]
    results = [
        {"idx": 1, "text": "子块1", "parent": 10, "score": 0.9},
        {"idx": 2, "text": "子块2", "parent": 10, "score": 0.8},
        {"idx": 3, "text": "子块3", "parent": 11, "score": 0.7},
    ]
    out = r._attach_parent(results, k=3)
    assert [item["parent"] for item in out] == [10, 11]
    assert out[0]["text"] == "父块一"
    assert out[0]["child_text"] == "子块1"


def test_attach_parent_falls_back_when_no_parent_found():
    r = HybridRetriever.__new__(HybridRetriever)
    r.parents = [{"idx": 10, "text": "父块一"}]
    results = [{"idx": 1, "text": "孤儿块", "parent": None, "score": 0.5}]
    out = r._attach_parent(results, k=3)
    assert out == results