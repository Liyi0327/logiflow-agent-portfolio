# LogiFlow Agent：物流订单履约异常诊断与处置系统

## 项目简介

LogiFlow Agent 是一个面向物流订单履约异常场景的 Agentic RAG 系统。系统接收物流异常工单后，会自动完成异常信息抽取、任务规划、工具调用、RAG 知识检索、异常诊断、处置方案生成、客服回复生成和结果校验。

本项目不是普通的物流知识库问答系统，而是一个面向业务流程的智能 Agent。它通过工具调用查询订单、物流轨迹、库存、仓库负载、承运商 SLA 等结构化数据，并结合 RAG 检索到的 SOP、赔付规则和历史案例，为异常诊断和处置方案生成提供依据。

## 项目亮点

* 基于 LangGraph 设计多节点 Agent 工作流
* 支持订单、轨迹、库存、仓库、承运商 SLA 等工具调用
* 构建轻量级 RAG 模块，支持物流 SOP、赔付规则、历史案例检索
* 接入大模型，根据业务数据和 RAG 证据生成异常诊断与处置方案
* 使用 Pydantic 约束结构化输出，提高结果稳定性
* 构造物流异常评测集，支持异常分类、JSON 合法率和证据召回数量评估
* 使用 Streamlit 搭建可视化 Demo，展示 Agent 执行轨迹和中间结果

## 应用场景

在物流、电商、仓储和客服运营场景中，订单履约异常非常常见，例如：

* 订单临近承诺送达时间但仍停留在中转中心
* 仓库有库存但订单迟迟未出库
* 物流轨迹长时间未更新
* 冷链订单可能超时
* 客户催单或投诉
* 承运商近期线路延迟率升高

LogiFlow Agent 可以辅助运营人员快速判断异常原因，并生成可执行的处置方案和客服回复。

## 系统流程

```text
用户输入异常工单
        ↓
异常信息抽取
        ↓
Agent 任务规划
        ↓
工具调用
订单查询 / 轨迹查询 / 库存查询 / 仓库查询 / SLA 查询 / 历史案例查询
        ↓
RAG 知识检索
SOP / 赔付规则 / 承运商协议 / 客服话术
        ↓
异常诊断
        ↓
处置方案生成
        ↓
结果校验
        ↓
结构化输出 + 客服回复 + 内部处置报告
```

## Demo 截图

### 首页

![Demo Home](assets/demo_home.png)

### Agent 执行轨迹

![Agent Trace](assets/agent_trace.png)

### 工具调用结果

![Tool Call](assets/tool_call.png)

### RAG 知识检索

![RAG Evidence](assets/rag_evidence.png)

### 评测结果

![Eval Result](assets/eval_result.png)

## 核心功能

### 1. 异常信息抽取

系统会从用户输入中提取订单号、异常类型、紧急程度、是否存在客户催单等信息。

示例输入：

```text
订单 OD202604180089 承诺今天 18:00 前送达，但现在物流轨迹显示还在杭州中转中心，客户已经催单，请判断原因并给出处置方案。
```

解析结果示例：

```json
{
  "order_id": "OD202604180089",
  "issue_type": "delivery_delay_risk",
  "urgency": "high",
  "customer_complaint": true
}
```

### 2. 工具调用

项目中封装了多个工具函数，用于模拟物流企业中的 OMS、WMS、TMS 和承运商 SLA 系统。

| 工具函数                     | 数据来源                   | 作用        |
| ------------------------ | ---------------------- | --------- |
| `query_order_info`       | `orders.csv`           | 查询订单基础信息  |
| `query_tracking_events`  | `tracking_events.csv`  | 查询物流轨迹    |
| `query_inventory_status` | `inventory.csv`        | 查询库存状态    |
| `query_warehouse_load`   | `warehouse_status.csv` | 查询仓库负载    |
| `query_carrier_sla`      | `carrier_sla.csv`      | 查询承运商 SLA |
| `query_similar_cases`    | `cases.csv`            | 查询历史相似案例  |

### 3. RAG 知识检索

RAG 模块会检索 `data/docs` 中的物流规则文档，包括：

* 物流异常处理 SOP
* 延迟赔付规则
* 承运商 SLA 协议
* 冷链异常处理规则
* 客服回复话术模板

系统会根据异常类型、订单状态、线路和 SLA 信息构造检索 Query，并召回相关证据。

### 4. 大模型诊断

系统会将工具调用结果和 RAG 检索证据传入大模型，用于生成：

* 异常原因
* 风险等级
* 处置动作
* 客服回复
* 是否需要人工复核

为了保证稳定性，模型输出会被约束为 JSON，并通过 Pydantic Schema 进行结构化校验。

### 5. 结果校验

系统会检查：

* 是否成功调用关键工具
* 是否召回 RAG 证据
* 是否生成处置动作
* 是否需要人工复核
* JSON 结构是否合法

## 技术栈

* Python
* LangGraph
* Streamlit
* FastAPI
* Pydantic
* OpenAI-compatible API
* DeepSeek API
* CSV 模拟业务系统
* 本地轻量 RAG 检索

## 项目结构

```text
logiflow-agent/
├── app/
│   └── main.py
├── frontend/
│   └── streamlit_app.py
├── logiflow_agent/
│   ├── agent.py
│   ├── tools.py
│   ├── rag.py
│   ├── schemas.py
│   ├── evaluator.py
│   ├── langgraph_workflow.py
│   └── llm_client.py
├── data/
│   ├── docs/
│   ├── eval_set/
│   ├── orders.csv
│   ├── tracking_events.csv
│   ├── inventory.csv
│   ├── warehouse_status.csv
│   ├── carrier_sla.csv
│   └── cases.csv
├── assets/
├── examples/
├── run_demo.py
├── run_eval.py
├── run_langgraph_demo.py
├── requirements.txt
└── README.md
```

## 快速开始

### 1. 创建虚拟环境

```bash
python -m venv .venv
```

Windows：

```bash
.venv\Scripts\activate
```

macOS / Linux：

```bash
source .venv/bin/activate
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 配置环境变量

在项目根目录创建 `.env` 文件：

```text
DEEPSEEK_API_KEY=your_api_key
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-v4-flash
```

### 4. 运行命令行 Demo

```bash
python run_demo.py
```

### 5. 运行 Streamlit Demo

```bash
streamlit run frontend/streamlit_app.py
```

### 6. 运行 LangGraph 工作流

```bash
python run_langgraph_demo.py
```

### 7. 运行评测

```bash
python run_eval.py
```

## 示例输入

```text
订单 OD202604180089 承诺今天 18:00 前送达，但现在物流轨迹显示还在杭州中转中心，客户已经催单，请判断原因并给出处置方案。
```

## 示例输出

系统会输出：

* 异常类型
* 风险等级
* 异常原因
* 处置动作
* 客服回复
* 工具调用结果
* RAG 证据
* 结果校验信息
* 结构化 JSON

## 评测设计

当前项目内置物流异常评测集，主要评估：

| 指标       | 含义               |
| -------- | ---------------- |
| 异常分类准确率  | 系统预测的异常类型是否正确    |
| JSON 合法率 | 输出是否符合结构化格式      |
| 平均证据数量   | 每次诊断召回的 RAG 证据数量 |

后续可扩展：

* RAG Hit@K
* Citation Accuracy
* Tool Call Accuracy
* Faithfulness
* 人工评分
* LLM-as-Judge

## 项目总结

本项目模拟真实物流履约异常处理流程，将 Agent 工作流、工具调用、RAG 检索、大模型生成、结构化输出和评测体系结合起来，展示了大模型在 ToB 业务场景中的落地方式。

与普通问答系统相比，本项目更关注：

* 业务流程执行
* 工具调用
* 证据增强
* 可控生成
* 结果校验
* 效果评测
