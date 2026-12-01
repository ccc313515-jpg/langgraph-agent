"""
第 1 步：手写原生 Function Calling（不依赖任何 Agent 框架）
目的：理解 ReAct 循环底层到底发生了什么——模型决定调工具 -> 执行工具 -> 结果回填 -> 模型再思考。

运行前：
1. 在 .env 里填好 DEEPSEEK_API_KEY
2. 命令行执行：python native_fc_demo.py
"""

import json
import os
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("DEEPSEEK_API_KEY")
BASE_URL = os.getenv("BASE_URL")
MODEL = os.getenv("MODEL_NAME")


# ---------- 工具 1：模拟查询天气 ----------
def get_weather(city: str) -> str:
    """模拟查询城市天气（真实项目可以接和风天气、高德天气等 API）"""
    mock = {
        "福州": "24℃，多云，东南风2级",
        "北京": "12℃，晴，北风3级",
        "上海": "20℃，小雨",
        "东京": "18℃，晴转多云",
    }
    return mock.get(city, f"暂无 {city} 的天气数据")


# ---------- 工具 2：计算器 ----------
def calculate(expression: str) -> str:
    """计算数学表达式，例如 '25 * 48'"""
    try:
        # 限制只能做数学运算，禁止调用内置函数（生产环境建议用 ast 安全解析）
        result = eval(expression, {"__builtins__": {}}, {})
        return str(result)
    except Exception as e:
        return f"计算错误：{e}"


# ---------- 工具 schema（这是给大模型看的说明书，告诉它有哪些工具、怎么传参） ----------
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询指定城市的当前天气。输入城市名称。",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名称，如福州、北京"}
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "计算数学表达式，支持加减乘除和括号。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "数学表达式，如 25*48"}
                },
                "required": ["expression"],
            },
        },
    },
]

# 工具名 -> 真正的 Python 函数，用来执行
tool_map = {"get_weather": get_weather, "calculate": calculate}


def llm_chat(messages):
    """调用 DeepSeek 接口，带工具定义"""
    resp = requests.post(
        f"{BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {API_KEY}"},
        json={
            "model": MODEL,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
        },
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


def agent_run(user_query: str, max_rounds: int = 6):
    """手写 ReAct 循环：思考 -> 调工具 -> 观察 -> 再思考，直到模型不再调工具"""
    messages = [{"role": "user", "content": user_query}]

    for round_idx in range(max_rounds):
        res = llm_chat(messages)
        msg = res["choices"][0]["message"]
        finish = res["choices"][0]["finish_reason"]

        # 模型决定要调工具
        if finish == "tool_calls":
            messages.append(msg)  # 把模型的工具调用意图加入历史
            for call in msg["tool_calls"]:
                name = call["function"]["name"]
                args = json.loads(call["function"]["arguments"])
                print(f"[第{round_idx + 1}轮] 调用工具: {name}, 参数: {args}")
                result = tool_map[name](**args)
                print(f"[工具返回] {result}\n")
                # 工具结果必须以 role=tool 回填，模型才能看到
                messages.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": str(result),
                })
        else:
            # 模型给出最终回答，结束循环
            return msg["content"]

    return "达到最大轮次，停止调用。"


if __name__ == "__main__":
    print("=== 手写原生 Function Calling Demo ===")
    q = "查一下福州天气，然后算一下 25*48 等于多少"
    print(f"用户问：{q}\n")
    answer = agent_run(q)
    print(f"最终回答：\n{answer}")
