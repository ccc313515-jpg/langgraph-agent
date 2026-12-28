# -*- coding: utf-8 -*-
"""工具层测试：异常兜底、算数、文档读写、笔记读写"""
import pytest

import agent_factory
import rag_tool
from tool_utils import robust, with_retry


# ---------- 容错装饰器 ----------


def test_robust_turns_exception_into_text():
    @robust
    def boom():
        raise ValueError("坏了")

    out = boom()
    assert "工具 boom 执行失败" in out
    assert "ValueError" in out


def test_with_retry_succeeds_after_failures():
    calls = {"n": 0}

    @with_retry(retries=2, base_delay=0)
    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("再试一次")
        return "ok"

    assert flaky() == "ok"
    assert calls["n"] == 3


# ---------- calculate ----------


def test_calculate_basic_and_math_funcs():
    assert agent_factory.calculate.invoke({"expression": "25*48"}) == "1200"
    assert float(agent_factory.calculate.invoke({"expression": "sqrt(16)"})) == 4.0


def test_calculate_error_is_swallowed():
    out = agent_factory.calculate.invoke({"expression": "1/0"})
    assert "执行失败" in out


# ---------- 文档读写（用 tmp 目录，不碰真实知识库） ----------


def test_list_docs_and_read_doc(tmp_path, monkeypatch):
    (tmp_path / "我的简历.md").write_text("简历正文", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("txt 正文", encoding="utf-8")
    monkeypatch.setattr(rag_tool, "DOCS_DIR", tmp_path)

    names = [n for n, _ in rag_tool.list_docs()]
    assert "我的简历.md" in names and "notes.txt" in names

    text, real_name = rag_tool.read_doc("简历")  # 支持部分文件名
    assert text == "简历正文"
    assert real_name == "我的简历.md"


def test_read_doc_cannot_escape_docs_dir(tmp_path, monkeypatch):
    (tmp_path / "ok.md").write_text("ok", encoding="utf-8")
    monkeypatch.setattr(rag_tool, "DOCS_DIR", tmp_path)

    with pytest.raises(FileNotFoundError):
        rag_tool.read_doc("../../agent_factory.py")


def test_read_document_tool_returns_text_and_error():
    out = agent_factory.read_document.invoke({"name": "不存在的文件"})
    assert "执行失败" in out


# ---------- 笔记读写 ----------


def test_write_and_read_note_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_factory, "NOTES_DIR", str(tmp_path))

    agent_factory.write_note.invoke({"title": "面试复盘", "content": "第一面问了 VPN"})
    assert agent_factory.read_note.invoke({"title": "面试复盘"}) == "第一面问了 VPN"


def test_read_missing_note_returns_error(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_factory, "NOTES_DIR", str(tmp_path))
    out = agent_factory.read_note.invoke({"title": "根本没写过"})
    assert "执行失败" in out