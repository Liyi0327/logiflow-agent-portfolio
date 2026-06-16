from __future__ import annotations

import json
from pathlib import Path
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from logiflow_agent import LogiFlowAgent
from logiflow_agent.evaluator import evaluate

st.set_page_config(page_title="LogiFlow Agent", layout="wide")
st.title("LogiFlow Agent：物流订单履约异常诊断与处置系统")
st.caption("Agentic RAG MVP：异常解析 → 工具调用 → RAG 检索 → 异常诊断 → 处置方案 → 结果校验")

agent = LogiFlowAgent(data_dir=ROOT / "data", docs_dir=ROOT / "data/docs")

sample = "订单 OD202604180089 承诺今天 18:00 前送达，但现在物流轨迹显示还在杭州中转中心，客户已经催单，请判断原因并给出处置方案。"
description = st.text_area("输入物流异常工单", value=sample, height=140)
order_id = st.text_input("订单号，可留空，系统会自动从文本中抽取", value="")

if st.button("运行 Agent", type="primary"):
    result = agent.run(description=description, order_id=order_id or None)

    st.subheader("一、Agent 执行轨迹")
    for step in result.steps:
        with st.expander(f"✅ {step.name}", expanded=False):
            st.write(step.detail)

    st.subheader("二、诊断结果")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("异常类型", result.diagnosis.issue_type)
    col2.metric("风险等级", result.diagnosis.risk_level)
    col3.metric("置信度", result.diagnosis.confidence)
    col4.metric("人工复核", "是" if result.diagnosis.need_human_review else "否")
    st.write(result.diagnosis.root_cause)

    st.subheader("三、工具调用结果")
    for tool in result.tool_results:
        with st.expander(f"{tool.tool_name} | {'成功' if tool.success else '无结果'}"):
            st.json(tool.data)

    st.subheader("四、RAG 检索证据")
    for ev in result.retrieved_evidence:
        with st.expander(f"{ev.source} | score={ev.score}"):
            st.write(ev.content)

    st.subheader("五、建议动作")
    for idx, action in enumerate(result.actions, start=1):
        st.write(f"{idx}. **[{action.priority}]** {action.action}（负责人：{action.owner}）")

    st.subheader("六、客服回复建议")
    st.info(result.customer_reply)

    st.subheader("七、内部处置报告")
    st.markdown(result.internal_report)

    st.subheader("八、结构化 JSON")
    st.json(json.loads(result.model_dump_json()))

with st.sidebar:
    st.header("评测")
    if st.button("运行内置评测集"):
        ev = evaluate(eval_csv=ROOT / "data/eval_set/logistics_eval.csv", data_dir=ROOT / "data", docs_dir=ROOT / "data/docs")
        st.metric("样本数", ev.total)
        st.metric("异常分类准确率", ev.issue_type_accuracy)
        st.metric("JSON 合法率", ev.json_valid_rate)
        st.metric("平均证据数", ev.average_evidence_count)
        st.json(ev.model_dump())
