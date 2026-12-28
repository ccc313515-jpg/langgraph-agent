"""
Streamlit 网页演示页
=====================
把同一个 Agent 套上网页界面，方便演示和录屏。

本地运行：streamlit run app.py
在线部署（Streamlit Community Cloud）：入口文件选 app.py，在 App 的 Secrets 里配 DEEPSEEK_API_KEY。

云端适配做了三件事：
1. Secrets → 环境变量（项目代码统一从 os.getenv 读配置）
2. 首次启动没有向量索引时自动建库（vectorstore/ 不进仓库）
3. 每个浏览器会话一个独立 thread_id，多人同时访问不会串记忆
"""

import os
import uuid

import streamlit as st

st.set_page_config(page_title="LangGraph 任务规划 Agent", page_icon="🤖", layout="wide")

# ---------- 云端适配 1：Secrets 同步到环境变量 ----------
_on_cloud = False
for _key in ("DEEPSEEK_API_KEY", "MODEL_NAME", "BASE_URL"):
    try:
        _val = st.secrets[_key]
    except Exception:
        continue
    if _val:
        if _key == "DEEPSEEK_API_KEY":
            _on_cloud = True
        if not os.getenv(_key):
            os.environ[_key] = str(_val)

# 云端服务器在海外，直接从 huggingface.co 下模型；本地仍走 rag_tool 里默认的 hf-mirror
if _on_cloud and not os.getenv("HF_ENDPOINT"):
    os.environ["HF_ENDPOINT"] = "https://huggingface.co"

from agent_factory import TOOLS, build_agent, stream_chat  # noqa: E402

REPO_URL = "https://github.com/ccc313515-jpg/langgraph-agent"


# ---------- 云端适配 2：首次启动自动建库 ----------
@st.cache_resource
def ensure_index() -> bool:
    """没有索引就现场建一个（下载 BGE 小模型 ~95MB + 向量化 106 个子块）"""
    import rag_tool

    if (rag_tool.INDEX_DIR / "index.faiss").exists():
        return False
    rag_tool.build_index()
    return True


@st.cache_resource
def get_agent():
    """Agent 只装配一次，Streamlit 每次交互重跑脚本时复用"""
    return build_agent()


if not (os.getenv("DEEPSEEK_API_KEY") or "").strip():
    st.error(
        "缺少 DEEPSEEK_API_KEY：本地请检查 `.env`；"
        "云端请在 App 的 Settings → Secrets 里配置 `DEEPSEEK_API_KEY = \"sk-...\"`。"
    )
    st.stop()

with st.spinner("首次启动：正在加载嵌入模型并构建知识库索引，约需 1~2 分钟…"):
    ensure_index()

agent = get_agent()

# ---------- 云端适配 3：每个会话独立 thread_id ----------
if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"web-{uuid.uuid4().hex[:8]}"
if "messages" not in st.session_state:
    st.session_state.messages = []

thread_id = st.session_state.thread_id

# ---------- 侧边栏 ----------
with st.sidebar:
    st.title("🤖 任务规划 Agent")
    st.caption("LangGraph · DeepSeek · FAISS · BGE")
    st.markdown(f"[GitHub 源码]({REPO_URL})")

    st.divider()
    st.subheader("会话")
    st.code(thread_id, language="")
    if st.button("清空对话（换新会话）", use_container_width=True):
        st.session_state.messages = []
        st.session_state.thread_id = f"web-{uuid.uuid4().hex[:8]}"
        st.rerun()

    st.divider()
    st.subheader("可用工具")
    for t in TOOLS:
        first_sentence = (t.description or "").split("。")[0]
        st.markdown(f"**`{t.name}`**  \n{first_sentence}")

    st.divider()
    st.caption(
        "默认知识库是 docs/ 下的 10 篇技术笔记；"
        "换 `DOCS_DIR` / `INDEX_DIR` 可切换成自己的语料（如求职资料）。"
    )

# ---------- 主区域 ----------
st.title("LangGraph 任务规划 Agent")
st.caption("会调用工具、会查本地知识库、能记住上下文")

if not st.session_state.messages:
    st.info(
        "试试这些问题：\n\n"
        "- RAG 的切块策略怎么选？\n"
        "- checkpointer 是干什么的？\n"
        "- TCP 为什么是三次握手而不是两次？\n"
        "- 知识库里有哪些资料？\n"
        "- 缓存雪崩和缓存击穿有什么区别？\n"
        "- 帮我算一下 1.96*sqrt(0.935*0.065/31)"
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