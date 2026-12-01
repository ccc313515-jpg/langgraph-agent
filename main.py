"""
命令行入口
============
只负责"读用户输入 -> 调 Agent -> 打印过程"，Agent 的装配在 agent_factory.py 里。

运行：python main.py
"""

from agent_factory import build_agent, stream_chat


def print_events(agent, query: str, thread_id: str) -> str:
    """把 stream_chat 产出的事件打印到控制台，返回最终回答"""
    print(f"\n[用户] {query}")
    answer = ""
    for ev in stream_chat(agent, query, thread_id):
        if ev["type"] == "tool_call":
            print(f"  -> 调用工具 {ev['name']}，参数 {ev['args']}")
        elif ev["type"] == "tool_result":
            text = ev["content"]
            brief = text if len(text) <= 200 else text[:200] + " …"
            print(f"  <- 工具返回 {brief}")
        elif ev["type"] == "final":
            answer = ev["content"]
            print(f"[助手] {answer}")
        elif ev["type"] == "error":
            answer = ev["content"]
            print(f"[错误] {answer}")
    return answer


def main():
    print("=== LangGraph ReAct Agent 已启动（输入 quit 退出）===")
    agent = build_agent()
    # 同一个 thread_id = 同一个会话，模型能记住前面说过的话
    thread = "chat-001"
    while True:
        try:
            q = input("\n你：").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in ("quit", "exit", "退出"):
            print("再见！")
            break
        if not q:
            continue
        print_events(agent, q, thread)


if __name__ == "__main__":
    main()
