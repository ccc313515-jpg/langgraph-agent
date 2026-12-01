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
def get_weather(city: str) -> str:
    """查询指定城市的当前天气。输入城市名称，例如 福州、北京、上海、东京。"""
    mock = {
        "福州": "24℃，多云，东南风2级",
        "北京": "12℃，晴，北风3级",
        "上海": "20℃，小雨",
        "东京": "18℃，晴转多云",
    }
    return mock.get(city, f"暂无 {city} 的天气数据")


@tool
@robust
def calculate(expression: str) -> str:
    """计算数学表达式，支持加减乘除和括号，例如 25*48、(12+8)/4。"""
    result = eval(expression, {"__builtins__": {}}, {})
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


TOOLS = [get_weather, calculate, write_note, read_note, search_knowledge]

SYSTEM_PROMPT = (
    "你是一个会用工具的助手。"
    "需要天气就调 get_weather，需要算数就调 calculate，"
    "需要记录或读取笔记就调 write_note / read_note。"
    "如果用户问的是专业知识、文档内容这类问题，先调 search_knowledge 查本地知识库，"
    "并基于检索结果回答；知识库里没有的内容，如实说不知道，不要编。"
    "回答简洁清楚。"
)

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
