from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict

from .agent import LogiFlowAgent
from .schemas import ActionItem, AgentResult, Diagnosis, Evidence, ToolResult


class LogiFlowState(TypedDict, total=False):
    description: str
    order_id: Optional[str]
    parsed: Dict[str, Any]
    plan: List[str]
    order: Dict[str, Any]
    tracking: List[Dict[str, Any]]
    inventory: Dict[str, Any]
    warehouse: Dict[str, Any]
    sla: Dict[str, Any]
    cases: List[Dict[str, Any]]
    tool_results: List[ToolResult]
    evidence: List[Evidence]
    diagnosis: Diagnosis
    actions: List[ActionItem]
    customer_reply: str
    validation: Dict[str, Any]
    report: str
    result: AgentResult


def build_logiflow_graph(data_dir: str | Path = "data", docs_dir: str | Path = "data/docs"):
    """Build a LangGraph workflow for the LogiFlow Agent.

    This is an optional advanced implementation. The normal `LogiFlowAgent.run`
    method is dependency-light and easier to debug. This graph version is here to
    demonstrate how the same process can be expressed as nodes and edges.
    """

    try:
        from langgraph.graph import END, StateGraph
    except ImportError as exc:
        raise ImportError(
            "LangGraph is not installed. Run `pip install langgraph` or install requirements.txt."
        ) from exc

    core = LogiFlowAgent(data_dir=data_dir, docs_dir=docs_dir)

    def parse_node(state: LogiFlowState) -> LogiFlowState:
        parsed = core._parse_issue(state["description"], state.get("order_id"))
        return {**state, "parsed": parsed, "order_id": parsed.get("order_id")}

    def plan_node(state: LogiFlowState) -> LogiFlowState:
        return {**state, "plan": core._plan(state["parsed"])}

    def tool_node(state: LogiFlowState) -> LogiFlowState:
        oid = state.get("order_id") or "UNKNOWN"
        order = core.store.query_order_info(oid)
        tracking = core.store.query_tracking_events(oid)
        inventory = core.store.query_inventory_status(order.get("sku_id", ""), order.get("warehouse_id", "")) if order else {}
        warehouse = core.store.query_warehouse_load(order.get("warehouse_id", "")) if order else {}
        sla = core.store.query_carrier_sla(order.get("carrier_id", ""), order.get("route", "")) if order else {}
        cases = core.store.query_similar_cases(state["parsed"].get("issue_type", "unknown"))
        tool_results = [
            ToolResult(tool_name="query_order_info", success=bool(order), data=order),
            ToolResult(tool_name="query_tracking_events", success=bool(tracking), data={"events": tracking}),
            ToolResult(tool_name="query_inventory_status", success=bool(inventory), data=inventory),
            ToolResult(tool_name="query_warehouse_load", success=bool(warehouse), data=warehouse),
            ToolResult(tool_name="query_carrier_sla", success=bool(sla), data=sla),
            ToolResult(tool_name="query_similar_cases", success=bool(cases), data={"cases": cases}),
        ]
        return {
            **state,
            "order": order,
            "tracking": tracking,
            "inventory": inventory,
            "warehouse": warehouse,
            "sla": sla,
            "cases": cases,
            "tool_results": tool_results,
        }

    def retrieve_node(state: LogiFlowState) -> LogiFlowState:
        query = core._build_rag_query(state["parsed"], state.get("order", {}), state.get("sla", {}))
        evidence = core.rag.retrieve(query, top_k=5)
        return {**state, "evidence": evidence}

    def diagnose_node(state: LogiFlowState) -> LogiFlowState:
        diagnosis, actions, customer_reply = core._diagnose_and_decide(
            parsed=state["parsed"],
            order=state.get("order", {}),
            tracking=state.get("tracking", []),
            inventory=state.get("inventory", {}),
            warehouse=state.get("warehouse", {}),
            sla=state.get("sla", {}),
            cases=state.get("cases", []),
            evidence=state.get("evidence", []),
        )
        return {**state, "diagnosis": diagnosis, "actions": actions, "customer_reply": customer_reply}

    def validate_node(state: LogiFlowState) -> LogiFlowState:
        validation = core._validate(
            state["diagnosis"],
            state.get("actions", []),
            state.get("evidence", []),
            state.get("tool_results", []),
        )
        return {**state, "validation": validation}

    def report_node(state: LogiFlowState) -> LogiFlowState:
        report = core._build_report(
            state.get("order_id") or "UNKNOWN",
            state["parsed"],
            state.get("order", {}),
            state.get("tracking", []),
            state.get("warehouse", {}),
            state.get("sla", {}),
            state["diagnosis"],
            state.get("actions", []),
            state.get("evidence", []),
            state.get("customer_reply", ""),
        )
        return {**state, "report": report}

    graph = StateGraph(LogiFlowState)
    graph.add_node("parse_issue", parse_node)
    graph.add_node("plan", plan_node)
    graph.add_node("call_tools", tool_node)
    graph.add_node("retrieve_docs", retrieve_node)
    graph.add_node("diagnose", diagnose_node)
    graph.add_node("validate", validate_node)
    graph.add_node("generate_report", report_node)

    graph.set_entry_point("parse_issue")
    graph.add_edge("parse_issue", "plan")
    graph.add_edge("plan", "call_tools")
    graph.add_edge("call_tools", "retrieve_docs")
    graph.add_edge("retrieve_docs", "diagnose")
    graph.add_edge("diagnose", "validate")
    graph.add_edge("validate", "generate_report")
    graph.add_edge("generate_report", END)
    return graph.compile()
