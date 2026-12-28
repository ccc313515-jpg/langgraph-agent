# -*- coding: utf-8 -*-
"""查询改写的降级路径与领域提示测试（不调用真实模型）"""
from pathlib import Path

import query_rewriter as qr
import rag_tool


def test_rewrite_empty_query():
    assert qr.rewrite("") == ""
    assert qr.rewrite("   ") == ""


def test_rewrite_cache_hit_without_llm(monkeypatch):
    monkeypatch.setattr(qr, "_cache", {"旧问题": "缓存里的改写"})
    assert qr.rewrite("旧问题") == "缓存里的改写"


def test_rewrite_falls_back_on_llm_error(monkeypatch):
    class Boom:
        def invoke(self, *args, **kwargs):
            raise RuntimeError("网络挂了")

    monkeypatch.setattr(qr, "_cache", {})
    monkeypatch.setattr(qr, "_get_llm", lambda: Boom())
    assert qr.rewrite("原始问题") == "原始问题"
    # 失败的结果不进缓存，下次还能重试
    assert "原始问题" not in qr._cache


def test_rewrite_rejects_overlong_or_multiline_output(monkeypatch):
    class FakeResp:
        content = "第一行\n第二行"

    class FakeLLM:
        def invoke(self, *args, **kwargs):
            return FakeResp()

    monkeypatch.setattr(qr, "_cache", {})
    monkeypatch.setattr(qr, "_get_llm", lambda: FakeLLM())
    assert qr.rewrite("问法") == "问法"


def test_system_prompt_lists_current_docs(tmp_path, monkeypatch):
    (tmp_path / "我的简历.md").write_text("x", encoding="utf-8")
    monkeypatch.setattr(rag_tool, "DOCS_DIR", tmp_path)

    prompt = qr._system_prompt()
    assert "我的简历.md" in prompt
    assert prompt.startswith(qr.SYSTEM_PROMPT)


def test_system_prompt_falls_back_without_docs(tmp_path, monkeypatch):
    monkeypatch.setattr(rag_tool, "DOCS_DIR", tmp_path / "不存在的目录")
    assert qr._system_prompt() == qr.SYSTEM_PROMPT