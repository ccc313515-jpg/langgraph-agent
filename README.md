# LangGraph 任务规划 Agent（含 RAG 知识库）

一个可运行、可扩展的 Agent 项目：基于 **LangGraph** 构建 ReAct 循环，支持工具调用、多轮记忆、本地知识库检索，并提供命令行与 Streamlit 网页两种交互方式。

> 定位：从"手写 Function Calling 循环"到"用框架搭 Agent"的完整实现路径，适合作为 Agent 方向的工程实践展示。

---

## 一、这个项目做了什么

一句话：**给大模型装上"手脚"（工具）和"外脑"（知识库），并让它记住上下文。**

具体能力：

| 能力 | 实现 | 说明 |
|---|---|---|
| 工具调用 | LangGraph `tools` 节点 + `@tool` | 模型自主决定调哪个工具、传什么参数 |
| ReAct 循环 | `create_agent` 编译出的有环图 | 思考 → 调工具 → 观察 → 再思考，直到给出最终答案 |
| 多轮记忆 | `MemorySaver` + `thread_id` | 同一会话内记住上文，不同会话彼此隔离 |
| 知识库问答 | FAISS + BGE 中文嵌入 | 检索本地文档片段作为上下文，减少幻觉 |
| 容错 | 工具层异常兜底 + 递归熔断 + 接口重试 | 工具报错不中断整条链路，模型可自行降级 |
| 双端界面 | CLI + Streamlit | 同一套 Agent 逻辑，两种入口 |

---

## 二、架构

### 1. Agent 推理循环（在线）

```mermaid
flowchart LR
    U["用户提问"] --> AG["Agent 节点<br/>DeepSeek 推理"]

    AG -->|"返回 tool_calls"| TN["工具节点<br/>执行对应函数"]
    TN -->|"ToolMessage 回填结果"| AG

    AG -->|"无 tool_calls"| ANS["最终回答"]

    TN --> W["get_weather"]
    TN --> C["calculate"]
    TN --> N["write_note / read_note"]
    TN --> K["search_knowledge"]

    K --> FA[("FAISS 向量索引")]
    FA --> BG["BGE-small-zh-v1.5<br/>文本向量化"]
```

关键点：`Agent → 工具 → Agent` 构成一个**带条件回边的环**。条件就是模型输出里有没有 `tool_calls`，没有则走向终点。这正是 ReAct 在工程上的落地形态。

### 2. 知识库构建（离线）

```mermaid
flowchart LR
    D["docs/ 文档<br/>PDF / TXT / MD"] --> L["加载与清洗"]
    L --> S["切块<br/>chunk_size=500<br/>overlap=80"]
    S --> E["BGE 嵌入<br/>文本 → 向量"]
    E --> V[("vectorstore/<br/>FAISS 索引")]
```

---

## 三、目录结构

```
agent-project/
├── agent_factory.py     # Agent 装配：工具 + 模型 + 记忆 → Agent
├── main.py              # 命令行入口
├── app.py               # Streamlit 网页入口
├── rag_tool.py          # RAG 核心：建库、加载索引、search_knowledge 工具
├── tool_utils.py        # 容错装饰器：robust（异常兜底）、with_retry（指数退避重试）
├── build_index.py       # 重建知识库索引
├── download_model.py    # 从魔搭下载 BGE 模型到本地
├── native_fc_demo.py    # 学习用：不依赖框架的手写 Function Calling 循环
├── docs/                # 知识库原始文档
├── models/              # 本地嵌入模型（gitignore）
├── vectorstore/         # FAISS 索引（gitignore）
├── requirements.txt     # 依赖清单
├── .env.example         # 配置模板（复制为 .env 后填 Key）
└── .gitignore
```

---

## 四、快速开始

### 1. 环境

Python 3.10+（开发环境为 3.12.10）。Windows / macOS / Linux 均可，**不需要虚拟机或 Docker**——大模型走云端 API，嵌入模型是几十 MB 的小模型，纯 CPU 足够。

```bash
python -m venv venv

# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 2. 配置 API Key

在项目根目录新建 `.env`：

```ini
DEEPSEEK_API_KEY=sk-你的密钥
BASE_URL=https://api.deepseek.com/v1
MODEL_NAME=deepseek-chat
```

DeepSeek 的接口兼容 OpenAI 格式，因此代码里直接用 `ChatOpenAI` 指向它的 `base_url`，不需要额外的 SDK。

### 3. 下载嵌入模型

```bash
python download_model.py
```

模型会下到 `models/bge-small-zh-v1.5/`，之后完全离线可用。

### 4. 建知识库索引

把你的 PDF / TXT / MD 放进 `docs/`，然后：

```bash
python build_index.py
```

输出示例：

```
[RAG] 读到 1 段原始内容，切成 6 个文本块
[RAG] 索引已保存到 .../vectorstore
```

### 5. 运行

```bash
# 命令行
python main.py

# 网页
streamlit run app.py
```

---

## 五、设计要点与踩坑记录

这一节是项目的技术含量所在，也是面试最容易被追问的部分。

### 1. 为什么先手写一遍再上框架

`native_fc_demo.py` 里用 `requests` 直接调 API，手动维护 `messages` 数组、手动解析 `tool_calls`、手动把结果以 `role=tool` 回填、手动限制轮次。

手写一遍才能说清楚：**模型从来没有真正"执行"过函数**，它只输出结构化的调用意图，执行发生在你的代码里。框架把这些封装掉了，但底层就是这套循环。

对应到 LangGraph：手写的 `while` 循环 = 图上的条件边；手写的 `messages.append` = 图的 State 累积。

### 2. 记忆不是把历史拼进 prompt

`MemorySaver` 是 checkpointer：图每执行完一个节点，就把整个 state 快照存下来，key 是 `configurable.thread_id`。下次同 `thread_id` 调用时自动恢复。

换 `SqliteSaver` 可落盘，换 `PostgresSaver` 可多实例共享。这也是 human-in-the-loop（中断-人工介入-恢复）的基础设施。

### 3. 工具异常必须自己消化

工具如果直接抛异常，LangGraph 的 tools 节点会让整条链路中断，用户看到的是一坨 traceback。

`tool_utils.robust` 的做法是：捕获异常 → 返回一段自然语言错误说明给模型 → 模型据此决定换参数重试、换工具、或如实告诉用户。这样**错误变成了模型可推理的输入**，而不是系统的崩溃。

实测（`read_note` 读不存在的笔记）：

```
<- 工具返回 工具 read_note 执行失败：FileNotFoundError: 找不到标题为「根本不存在的笔记」的笔记。请换个参数或换一种方式。
[助手] 没有找到标题为「根本不存在的笔记」的笔记，读取失败（文件不存在）。可能是标题记错了，或者这条笔记还没创建过。
```

### 4. 熔断与重试是两层不同的保险

- `recursion_limit=15`：**图级别**熔断，防止"调工具→不满意→再调"的死循环，超限抛 `GraphRecursionError`，捕获后给兜底回答。
- `max_retries=2` + `timeout=60`（在 `ChatOpenAI` 上）：**接口级别**重试，处理网络抖动和限流。

两者不能互相替代：前者防逻辑死循环，后者防瞬时故障。

### 5. 踩过的坑（真实记录）

| 问题 | 现象 | 解决 |
|---|---|---|
| Windows CMD 续行 | 照抄 Linux 的 `\` 续行，报 `Directory '\' is not installable` | Windows 用单行，或 `^` 续行（`^` 后不能有空格） |
| pip 直连超时 | `ReadTimeoutError` 连 pypi.org | 换清华源 `-i https://pypi.tuna.tsinghua.edu.cn/simple` |
| HF 镜像太慢 | `hf-mirror.com` 实测 0.12 MB/s，95MB 模型要十几分钟 | 改从 ModelScope 下载，约 1 MB/s，见 `download_model.py` |
| API 变更（1） | `create_react_agent` 在 langgraph 1.x 已弃用 | 改用 `langchain.agents.create_agent`，参数 `prompt` → `system_prompt` |
| API 变更（2） | `HuggingFaceEmbeddings(model_name=...)` 报参数错误 | langchain-huggingface 1.3 改为 `model=`，用 `inspect.signature` 先探再写 |
| 虚拟环境失效 | 新开终端后 `python main.py` 报 `No module named 'dotenv'` | 激活状态只在当前窗口有效，每次新窗口需重新 `venv\Scripts\activate` |

### 6. 检索为什么不直接上向量数据库

FAISS 单机可承载几万到几百万向量，个人项目和中小规模业务完全够用，零部署成本。数据量再大、或需要分布式与多租户，才考虑 Milvus / Qdrant。

BGE-small-zh-v1.5 约 95MB，CPU 推理，中文语义匹配在同体量模型里表现靠前，是资源受限场景的合理选择。

### 7. 关于幻觉的约束

`search_knowledge` 之外，system prompt 里明确写了"知识库里没有的内容，如实说不知道，不要编"。实测问"知识库里有没有讲 Kubernetes 的内容"，模型检索后如实回答没有，没有编造。

---

## 六、可以继续做的方向

- 混合检索：FAISS 向量召回 + BM25 关键词召回，RRF 融合排序
- 重排序：接 bge-reranker 对候选片段二次打分，只保留最相关的前几条
- 持久化记忆：`MemorySaver` → `SqliteSaver`，重启不丢会话
- 评测：构造问答对，量化检索命中率与回答准确率
- 部署：FastAPI 包一层 HTTP 接口，或 Streamlit Community Cloud

---

## 七、说明

- 天气工具为模拟数据，用于演示工具调用链路；接入真实 API（如和风天气）只需替换 `get_weather` 内部实现。
- `docs/` 内的示例文档为自整理的 Agent / RAG 面试知识点，可替换为任意自己的资料。
