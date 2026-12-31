"""
Agent 装配工厂
================
把"工具 + 模型 + 记忆 + Agent"的组装逻辑集中在这里，
命令行(main.py) 和 网页(app.py) 都从这里拿同一个 Agent，避免两份代码各写一遍。

对外提供：
- build_agent()      返回装配好的 agent
- stream_chat()      跑一轮对话，逐条产出事件（供界面渲染）
"""

import os
from datetime import date
from math import ceil, exp, floor, log, pow as _pow, sqrt

from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphRecursionError

from rag_tool import search_knowledge
from tool_utils import robust

load_dotenv()

# 笔记统一放在项目下的 notes/ 目录
NOTES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "notes")

# ============ 工具定义 ============
# 注意装饰器顺序：@tool 在最外层，@robust 在内层，
# 这样 @tool 拿到的是 robust 包装后的函数，异常在进入 Agent 之前就被消化掉。


@tool
@robust
def list_documents() -> str:
    """列出知识库里有哪些文档。不确定用户提供了哪些资料、或想确认文件是否存在时先用它。"""
    from rag_tool import DOCS_DIR, list_docs

    items = list_docs()
    if not items:
        return f"知识库目录 {DOCS_DIR} 里还没有文档。"
    lines = [f"- {name}（{size / 1024:.0f} KB）" for name, size in items]
    return "知识库里的文档：\n" + "\n".join(lines)


@tool
@robust
def read_document(name: str) -> str:
    """读取知识库里某份文档的完整原文，用于逐条分析简历或 JD。
    输入文件名，可以只给部分名字，例如 我的简历、JD、面经。"""
    from rag_tool import read_doc

    text, real_name = read_doc(name)
    limit = 6000
    if len(text) > limit:
        return (
            f"【{real_name}】原文前 {limit} 字（全文共 {len(text)} 字，已截断）：\n"
            + text[:limit]
            + "\n...（内容过长，已截断）"
        )
    return f"【{real_name}】\n{text}"


@tool
@robust
def calculate(expression: str) -> str:
    """计算数学表达式。支持加减乘除、括号、幂运算，以及 sqrt / log / exp / floor / ceil / abs / round。
    例如 25*48、(12+8)/4、sqrt(2)、1.96*sqrt(0.934*0.066/61)。"""
    # eval 默认禁用全部内置函数，这里只放行数学函数，避免表达式注入
    safe = {
        "sqrt": sqrt,
        "log": log,
        "exp": exp,
        "floor": floor,
        "ceil": ceil,
        "pow": _pow,
        "abs": abs,
        "round": round,
        "min": min,
        "max": max,
    }
    result = eval(expression, {"__builtins__": {}}, safe)
    return str(result)


@tool
@robust
def write_note(title: str, content: str) -> str:
    """把一段文字保存成本地备忘笔记，保存到项目目录 notes/ 下。输入标题和正文。"""
    safe = "".join(c for c in title if c not in '\\/:*?"<>|') or "note"
    os.makedirs(NOTES_DIR, exist_ok=True)
    path = os.path.join(NOTES_DIR, f"{safe}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"已保存笔记：{path}"


@tool
@robust
def read_note(title: str) -> str:
    """读取之前保存的笔记内容。输入笔记标题。"""
    safe = "".join(c for c in title if c not in '\\/:*?"<>|') or "note"
    path = os.path.join(NOTES_DIR, f"{safe}.txt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到标题为「{title}」的笔记")
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


TOOLS = [
    list_documents,
    read_document,
    search_knowledge,
    calculate,
    write_note,
    read_note,
]

SYSTEM_PROMPT = f"""你是一个带本地知识库的助理，默认用于求职场景：知识库里通常放着用户的简历、目标岗位 JD、面经和自己整理的项目笔记（也可以换成技术笔记等其他语料，此时按知识库里的内容回答）。

今天是 {date.today().isoformat()}，判断简历里的时间是否合理时以此为准，不要当成未来。

工作方式：
1. 不确定知识库里有什么，先调 list_documents 看一眼。
2. 找要点、做对比、查细节时调 search_knowledge——它做的是向量 + 关键词混合检索，返回最相关的几节。
3. 需要逐条分析整份材料时调 read_document 读原文。**同一份文档在一轮对话里读一次就够，不要反复读。**
4. 需要记录面试复盘或待办时，用 write_note 存下来，下次用 read_note 读回。
5. 给建议必须具体到"哪一句有问题、改成什么"，不要给"建议突出亮点"这种空话。
6. 简历和 JD 里没有的经历不要替用户编。缺什么就直说缺什么，以及可以怎么补。

涉及数字（薪资、年限、比例、置信区间）时用 calculate 算，别口算错。

回答简洁、直接、可执行。"""

# 最大递归轮次熔断：防止模型一直调工具停不下来
RECURSION_LIMIT = 15


def build_agent():
    """装配 Agent：模型 + 工具 + 记忆"""
    llm = ChatOpenAI(
        model=os.getenv("MODEL_NAME", "deepseek-chat"),
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url=os.getenv("BASE_URL", "https://api.deepseek.com/v1"),
        temperature=0.3,
        timeout=60,
        max_retries=2,  # 模型接口调用失败时自动重试，属于另一层容错
    )
    return create_agent(
        model=llm,
        tools=TOOLS,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=MemorySaver(),
    )


def stream_chat(agent, user_query: str, thread_id: str = "default"):
    """跑一轮对话，逐条产出事件，界面层按需渲染。

    产出的事件类型：
      {"type": "tool_call",   "name": 工具名, "args": 参数}
      {"type": "tool_result", "name": 工具名, "content": 结果}
      {"type": "final",       "content": 最终回答}
      {"type": "error",       "content": 错误说明}
    """
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": RECURSION_LIMIT,
    }
    try:
        seen = 0
        final = ""
        for chunk in agent.stream(
            {"messages": [("human", user_query)]},
            config=config,
            stream_mode="values",
        ):
            msgs = chunk["messages"]
            for msg in msgs[seen:]:
                tool_calls = getattr(msg, "tool_calls", None)
                if tool_calls:
                    for tc in tool_calls:
                        yield {"type": "tool_call", "name": tc["name"], "args": tc["args"]}
                elif msg.__class__.__name__ == "ToolMessage":
                    yield {
                        "type": "tool_result",
                        "name": getattr(msg, "name", "") or "tool",
                        "content": str(msg.content),
                    }
            seen = len(msgs)
            final = msgs[-1].content
        yield {"type": "final", "content": final}
    except GraphRecursionError:
        yield {"type": "error", "content": "达到最大轮次，已停止（防止无限循环）。"}
    except Exception as e:
        yield {"type": "error", "content": f"执行出错：{type(e).__name__}: {e}"}
