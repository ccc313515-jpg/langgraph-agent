"""
Streamlit 网页演示页
=====================
把同一个 Agent 套上网页界面，方便演示和录屏。

运行：streamlit run app.py
"""

import streamlit as st

from agent_factory import TOOLS, build_agent, stream_chat

st.set_page_config(page_title="LangGraph 任务规划 Agent", page_icon="🤖", layout="wide")


@st.cache_resource
def get_agent():
    """Agent 只装配一次，Streamlit 每次交互重跑脚本时复用"""
    return build_agent()


agent = get_agent()

# ---------- 会话状态 ----------
if "thread_no" not in st.session_state:
    st.session_state.thread_no = 0
if "messages" not in st.session_state:
    st.session_state.messages = []

thread_id = f"web-{st.session_state.thread_no}"

# ---------- 侧边栏 ----------
with st.sidebar:
    st.title("🤖 任务规划 Agent")
    st.caption("LangGraph · DeepSeek · FAISS · BGE")

    st.divider()
    st.subheader("会话")
    st.code(thread_id, language="")
    if st.button("清空对话（换新会话）", use_container_width=True):
        st.session_state.messages = []
        st.session_state.thread_no += 1
        st.rerun()

    st.divider()
    st.subheader("可用工具")
    for t in TOOLS:
        first_sentence = (t.description or "").split("。")[0]
        st.markdown(f"**`{t.name}`**  \n{first_sentence}")

    st.divider()
    st.caption("知识库改动后，先在终端运行 `python build_index.py` 重建索引。")

# ---------- 主区域 ----------
st.title("LangGraph 任务规划 Agent")
st.caption("会调用工具、会查本地知识库、能记住上下文")

if not st.session_state.messages:
    st.info(
        "试试这些问题：\n\n"
        "- RAG 的切块策略怎么选？\n"
        "- checkpointer 是干什么的？\n"
        "- 知识库里有哪些资料？\n"
        "- 对照 JD 看看我的简历还缺什么\n"
        "- 把这次面试复盘记成笔记，标题叫一面复盘"
    )

# 历史消息
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("steps"):
            with st.expander(f"工具调用过程（{len(m['steps'])} 步）"):
                for line in m["steps"]:
                    st.text(line)

# 输入
prompt = st.chat_input("输入你的问题…")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        steps = []
        answer = ""
        status = st.status("Agent 执行中…", expanded=True)
        for ev in stream_chat(agent, prompt, thread_id):
            if ev["type"] == "tool_call":
                line = f"→ {ev['name']}({ev['args']})"
                steps.append(line)
                status.write(f"🔧 调用 `{ev['name']}`，参数 `{ev['args']}`")
            elif ev["type"] == "tool_result":
                text = ev["content"]
                brief = text if len(text) <= 300 else text[:300] + " …"
                steps.append(f"← {ev['name']}: {brief}")
            elif ev["type"] == "final":
                answer = ev["content"]
            elif ev["type"] == "error":
                answer = f"⚠️ {ev['content']}"

        status.update(label=f"完成，共 {len(steps)} 次工具调用", state="complete", expanded=False)
        st.markdown(answer or "（没有拿到回答）")

    st.session_state.messages.append(
        {"role": "assistant", "content": answer or "（没有拿到回答）", "steps": steps}
    )
