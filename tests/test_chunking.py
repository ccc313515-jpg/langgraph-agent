# -*- coding: utf-8 -*-
"""切块相关单元测试：按标题切节、子块加标题前缀"""
import pytest
from langchain_text_splitters import RecursiveCharacterTextSplitter

import rag_tool


def _splitter(size=250, overlap=50):
    return RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)


def test_markdown_sections_splits_nested_heading():
    text = "# 总标题\n开头\n\n## 第一节\n内容A\n\n## 第二节\n内容B"
    sections = rag_tool._markdown_sections(text)

    paths = [tuple(p) for p, _ in sections]
    assert ("总标题", "第一节") in paths
    assert ("总标题", "第二节") in paths

    body = {tuple(p): b for p, b in sections}
    assert body[("总标题", "第一节")] == "内容A"
    assert body[("总标题", "第二节")] == "内容B"


def test_plain_text_without_heading_is_one_section():
    sections = rag_tool._markdown_sections("没有标题的一段话。")
    assert len(sections) == 1
    assert sections[0][0] == []
    assert sections[0][1] == "没有标题的一段话。"


def test_build_units_prefixes_parent_and_children():
    text = "# 文档\n## 第一节\n" + "测" * 600
    units = rag_tool.build_units(text, "笔记.md", _splitter())

    assert len(units) == 1
    parent_text, section, children = units[0]
    assert section == "第一节"
    assert parent_text.startswith("【笔记")
    # 子块也要带标题前缀，否则上下文丢了
    assert all(c.startswith("【笔记") for c in children)
    # 一节 600 字，250 字一块，至少切成 3 块
    assert len(children) >= 3


def test_build_units_drops_duplicated_doc_title():
    # 一级标题和文件名同名时应该去掉，避免「笔记 > 笔记」重复
    text = "# 笔记\n## 小节\n内容"
    units = rag_tool.build_units(text, "笔记.md", _splitter())
    parent_text, section, _ = units[0]
    assert "【笔记 > 小节】" in parent_text
    assert section == "小节"


@pytest.mark.parametrize("bad", ["", "   ", "\n\n"])
def test_empty_or_blank_text_produces_no_sections(bad):
    assert rag_tool._markdown_sections(bad) == []