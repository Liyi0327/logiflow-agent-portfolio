from __future__ import annotations

from pathlib import Path

from logiflow_agent.langgraph_workflow import build_logiflow_graph

ROOT = Path(__file__).resolve().parent
workflow = build_logiflow_graph(data_dir=ROOT / "data", docs_dir=ROOT / "data/docs")
state = workflow.invoke(
    {
        "description": "订单 OD202604180089 承诺今天 18:00 前送达，但现在物流轨迹显示还在杭州中转中心，客户已经催单，请判断原因并给出处置方案。",
        "order_id": None,
    }
)
print(state["report"])
print("\n诊断：", state["diagnosis"].model_dump())
