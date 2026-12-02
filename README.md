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
| 混合检索 | FAISS 向量 + BM25 关键词 + 加权 RRF | 两路召回互补，比纯向量 Recall@1 提升 13.7 个百分点 |
| 重排序 | bge-reranker-base（Cross-Encoder） | 召回 10 条 → 精排取 3 条，MRR 0.970 → 0.977 |
| 检索评测 | 22 题标注集，Recall@1 / Recall@3 / MRR | 每个优化都有数字支撑，不靠"感觉变好了" |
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
    K --> BM[("BM25 倒排索引<br/>jieba 分词")]
    FA --> BG["BGE-small-zh-v1.5<br/>文本向量化"]
    FA --> RRF["加权 RRF 融合<br/>向量 0.5 / BM25 1.0"]
    BM --> RRF
    RRF --> RK["召回 10 条候选"]
    RK --> CE["Cross-Encoder 重排序<br/>bge-reranker-base"]
    CE --> CTX["精排 Top-3<br/>回填为 ToolMessage"]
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
├── retriever.py         # 混合检索：向量 + BM25 + 加权 RRF 融合
├── reranker.py          # 重排序：Cross-Encoder 精排，召回之后的第二段
├── tool_utils.py        # 容错装饰器：robust（异常兜底）、with_retry（指数退避重试）
├── build_index.py       # 重建知识库索引
├── download_model.py    # 从魔搭下载模型（嵌入 / 重排序）
├── native_fc_demo.py    # 学习用：不依赖框架的手写 Function Calling 循环
├── docs/                # 知识库原始文档（5 篇，切成 21 块）
├── eval/                # 检索评测：标注题集 + 四模式对比 + 权重扫描 + 消融实验
├── models/              # 本地模型（gitignore，约 1.2 GB）
├── vectorstore/         # FAISS 索引 + chunks.json（gitignore）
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

### 3. 下载本地模型

```bash
python download_model.py          # 嵌入模型，约 96 MB（必须）
python download_model.py rerank   # 重排序模型，约 1.1 GB（可选，跳过则自动降级为不重排）
```

模型会下到 `models/` 下，之后完全离线可用。重排序模型没下也不影响运行，`reranker.py` 会自动跳过精排。

### 4. 建知识库索引

把你的 PDF / TXT / MD 放进 `docs/`，然后：

```bash
python build_index.py
```

输出示例：

```
[RAG] 读到 5 段原始内容，切成 21 个文本块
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

## 六、检索优化：混合检索 + 重排序（带评测）

### 1. 先有评测，才谈优化

没有评测，"优化"就只能靠感觉。本项目的做法是在检索层做评测，不调用大模型：

- **22 道题**，每道题标一个 `gold` 关键词——答案所在的那个块里必然出现的字符串；
- **判定命中**：返回的 Top-K 个块里，有任何一个包含该关键词，即算命中；
- 因为不调模型、不判语义，结果**可复现、零成本、秒级**。

指标：

| 指标 | 含义 |
|---|---|
| Recall@1 | 排第一的块就是正确答案的比例 |
| Recall@3 | 前三个块里有正确答案的比例（对应实际喂给模型的上下文量） |
| MRR@3 | 第一个正确结果排名的倒数均值，越接近 1 越好，区分度比 Recall 更细 |

### 2. 评测集本身的两个坑

**坑一：语料太小，指标会虚高。** 最初知识库只有 6 个块，Top-3 等于看了半个库，三种检索方式全是 100%，完全测不出差异。扩到 5 篇文档 22 个块之后才有区分度。

**坑二：出题时照抄原文，等于泄题。** 第一版题目直接用了文档里的词（"缓存穿透是什么"），BM25 靠字面匹配必然全中。改成口语化提问（"有人一直查数据库里根本不存在的 id 怎么防"），并特意加了一篇**和已有文档撞词**的干扰文档（Redis 缓存 vs HTTP 缓存），才让两条召回路径真正拉开差距。

这两点也是面试里值得主动讲的：**评测集的质量比评测脚本重要得多。**

### 3. 结果

环境：BGE-small-zh-v1.5 + 21 块语料 + 22 题，K=3。

| 检索方式 | Recall@1 | Recall@3 | MRR@3 |
|---|---|---|---|
| 纯向量（改造前） | 81.8% | 100% | 0.902 |
| 纯关键词 BM25 | 95.5% | 100% | 0.970 |
| 混合检索（本项目） | **95.5%** | 100% | **0.970** |

按问题类型拆分：

| 检索方式 | 关键词型（11 题） | 口语改写型（11 题） |
|---|---|---|
| 纯向量 | MRR 0.91 | MRR 0.89 |
| 纯关键词 | MRR 0.94 | MRR 1.00 |
| 混合 | MRR 0.94 | MRR 1.00 |

三条结论，都反直觉，也都能在面试里展开讲：

1. **在这套语料上，BM25 单独就是很强的基线，纯向量明显不如它。** 知识库是术语密集的中文技术笔记，提问和原文共享大量专有名词，字面匹配的性价比极高。
2. **等权 RRF 反而比纯 BM25 差（86.4%）。** 融合不是无脑加一路就变好——弱的那一路会把强的那一路的正确结果往下挤。
3. **所以先做评测再调参数，比先选算法更重要。**

需要说明的边界：这个结论只对"小规模、术语密集"的语料成立。语料变大、提问口语化程度变高时，向量的语义泛化能力会变得不可替代，届时权重应重新扫。

### 4. 顺带修掉一个真 bug：检索指令被加了两次

BGE 中文模型有个规定动作：**query 侧要加指令前缀「为这个句子生成表示以用于检索相关文章：」，文档侧不加。** 漏了它，query 和文档就落在两个不同的语义空间里，向量召回会明显变差。

项目里原本在 `retriever.py` 手动拼了这个前缀，后来又在嵌入模型层用 `query_encode_kwargs` 加了一次，等于拼了两遍。修复方式是**把前缀统一收到嵌入模型一处**，检索器只传原始 query。

顺带一个 API 变更：新版 `langchain-huggingface`（1.3.0）删掉了 `query_instruction` / `embed_instruction` 参数，改成 `query_encode_kwargs={"prompt": ...}` 透传给 `SentenceTransformer.encode`。

### 5. 权重是扫出来的，不是拍脑袋

`eval/tune_weight.py` 固定 BM25 权重为 1.0，让向量权重从 0 扫到 1.5，每个值都跑完整的 22 题评测：

| 向量权重 | 0.0 | 0.2 | 0.3 | 0.4 | 0.5 | 0.7 | 1.0 | 1.5 |
|---|---|---|---|---|---|---|---|---|
| Recall@1 | 95.5% | 95.5% | 95.5% | 95.5% | 95.5% | 90.9% | 86.4% | 86.4% |
| MRR@3 | 0.970 | 0.970 | 0.970 | 0.970 | 0.970 | 0.947 | 0.924 | 0.924 |

0 到 0.5 是一个平台期。最终取 **0.5** 而不是 0：性能与最强基线持平，但保留了语义通道，用来兜住"提问和原文完全没有字面重合"的情况——这类问题在本次评测集里没有，但在真实使用中一定会有。

复现命令：

```bash
python eval/eval_retrieval.py        # 四种检索方式对比
python eval/tune_weight.py           # 融合权重扫描
python eval/ablation.py              # 重排序消融实验
```

### 6. 两段式检索：召回之后再加一层重排序

向量检索和 BM25 都是**双塔**结构：问题和文档各自独立编码，再比较两个向量的方向。好处是快，几百万条也能秒查；代价是**问题和文档从来没有被放在一起看过**，细粒度的相关性判断不了。

Cross-Encoder 反过来：把「问题 + 候选片段」拼成一个输入送进模型，让它直接打相关性分数。注意力能同时看到问题词和片段里的对应内容，判断准得多；代价是每一对候选都要跑一次前向，不可能对全库做。

所以工业界的标准做法是两段：

```
召回（粗排：快、覆盖广）→ 重排序（精排：准、只看前几条）
```

本项目召回 10 条候选，用 `bge-reranker-base` 精排后取前 3 条，CPU 上耗时约 1 秒。

接上之后 MRR 从 0.970 提到 0.977，关键词型问题的 MRR 从 0.94 提到 1.00（"回表是什么意思"从第 3 位提到第 1 位）。但也有一题从第 1 位掉到第 2 位——**重排序不是单调变好**。

### 7. 消融实验：这 1.1 GB 到底值不值

同一层重排序，接在不同质量的召回后面，收益完全不同：

| 配置 | Recall@1 | Recall@3 | MRR@3 |
|---|---|---|---|
| 纯向量 top-3（无重排） | 81.8% | 100% | 0.902 |
| 纯向量 召回10 + 重排序 | **95.5%** | 100% | **0.977** |
| 纯 BM25 top-3（无重排） | 95.5% | 100% | 0.970 |
| 纯 BM25 召回10 + 重排序 | 95.5% | 100% | 0.977 |
| 混合 top-3（无重排） | 95.5% | 100% | 0.970 |
| 混合 召回10 + 重排序 | 95.5% | 100% | 0.977 |

一张表说明一件事：**重排序只能在候选池里重新排序，找不回没被召回的片段。**

- 接在弱召回（纯向量）后面：补回 13.7 个百分点，几乎是白捡；
- 接在强召回（BM25 / 混合）后面：只微调顺序，+0.007。

这条结论直接决定工程取舍：召回已经很强时，重排序性价比低，预算应该花在扩召回上；召回弱但候选池够大时，重排序是最便宜的补救手段。

**一个诚实的局限**：本评测用"gold 关键词是否出现在返回的块里"判定命中，这只是代理指标。重排序把某题从第 1 压到第 2 时，其实是它认为另一个块更相关——这种分歧说明关键词判定不能完全代表相关性。严谨的检索评测要用人工标注的 qrels 算 nDCG，那是下一步的事。

---

## 七、可以继续做的方向

- 严谨评测：把关键词命中换成人工相关性标注（qrels）+ nDCG
- 分层索引：父块检索、子块喂给模型，兼顾召回精度和上下文完整性
- 查询改写：把口语化提问先改写成检索友好的表达，再走召回
- 持久化记忆：`MemorySaver` → `SqliteSaver`，重启不丢会话
- 部署：FastAPI 包一层 HTTP 接口，或 Streamlit Community Cloud

---

## 八、说明

- 天气工具为模拟数据，用于演示工具调用链路；接入真实 API（如和风天气）只需替换 `get_weather` 内部实现。
- `docs/` 内的示例文档为自整理的 Agent / RAG 面试知识点，可替换为任意自己的资料。
