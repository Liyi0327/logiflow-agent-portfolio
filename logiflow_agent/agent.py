from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .rag import SimpleRAG
from .schemas import ActionItem, AgentResult, AgentStep, Diagnosis, Evidence, ToolResult
from .tools import DataStore, parse_datetime
from .llm_client import generate_llm_solution


class LogiFlowAgent:
    """Logistics exception diagnosis agent.

    MVP implementation uses deterministic rules + local retrieval so that it can
    run without paid LLM API keys. The workflow mirrors Agentic RAG:
    parse -> plan -> tool calls -> RAG -> diagnose -> validate -> report.
    """

    DEFAULT_NOW = datetime(2026, 4, 18, 14, 20)

    def __init__(self, data_dir: str | Path = "data", docs_dir: str | Path = "data/docs"):
        self.data_dir = Path(data_dir)
        self.store = DataStore(self.data_dir)
        self.rag = SimpleRAG(docs_dir)

    def run(self, description: str, order_id: Optional[str] = None) -> AgentResult:
        steps: List[AgentStep] = []
        tool_results: List[ToolResult] = []

        parsed = self._parse_issue(description, order_id)  #从用户的输入，异常信息抽取
        steps.append(AgentStep(name="异常信息抽取", detail=json.dumps(parsed, ensure_ascii=False)))
        oid = parsed.get("order_id") or "UNKNOWN"

        plan = self._plan(parsed)
        steps.append(AgentStep(name="Agent 任务规划", detail=" -> ".join(plan)))

        #工具调用
        order = self.store.query_order_info(oid)
        tool_results.append(ToolResult(tool_name="query_order_info", success=bool(order), data=order))

        tracking = self.store.query_tracking_events(oid)
        tool_results.append(ToolResult(tool_name="query_tracking_events", success=bool(tracking), data={"events": tracking}))

        inventory: Dict[str, Any] = {}
        warehouse: Dict[str, Any] = {}
        sla: Dict[str, Any] = {}
        cases: List[Dict[str, Any]] = []

        if order:
            inventory = self.store.query_inventory_status(order.get("sku_id", ""), order.get("warehouse_id", ""))
            warehouse = self.store.query_warehouse_load(order.get("warehouse_id", ""))
            sla = self.store.query_carrier_sla(order.get("carrier_id", ""), order.get("route", ""))

        tool_results.append(ToolResult(tool_name="query_inventory_status", success=bool(inventory), data=inventory))
        tool_results.append(ToolResult(tool_name="query_warehouse_load", success=bool(warehouse), data=warehouse))
        tool_results.append(ToolResult(tool_name="query_carrier_sla", success=bool(sla), data=sla))

        issue_type = parsed.get("issue_type", "unknown")
        cases = self.store.query_similar_cases(issue_type)
        tool_results.append(ToolResult(tool_name="query_similar_cases", success=bool(cases), data={"cases": cases}))
        steps.append(AgentStep(name="工具调用", detail=f"完成 {sum(1 for r in tool_results if r.success)}/{len(tool_results)} 个工具调用"))

        #RAG检索
        query = self._build_rag_query(parsed, order, sla)
        evidence = self.rag.retrieve(query, top_k=5)
        steps.append(AgentStep(name="RAG 知识检索", detail=f"召回 {len(evidence)} 条证据"))

        diagnosis, actions, customer_reply = self._diagnose_and_decide(
            parsed=parsed,
            order=order,
            tracking=tracking,
            inventory=inventory,
            warehouse=warehouse,
            sla=sla,
            cases=cases,
            evidence=evidence,
        )
        steps.append(AgentStep(name="异常诊断", detail=diagnosis.root_cause))

        validation = self._validate(diagnosis, actions, evidence, tool_results)
        steps.append(AgentStep(name="结果校验", detail=json.dumps(validation, ensure_ascii=False)))

        report = self._build_report(oid, parsed, order, tracking, warehouse, sla, diagnosis, actions, evidence, customer_reply)
        steps.append(AgentStep(name="报告生成", detail="已生成内部处置报告和客服回复"))

        return AgentResult(
            order_id=oid,
            parsed_issue=parsed,
            steps=steps,
            tool_results=tool_results,
            retrieved_evidence=evidence,
            diagnosis=diagnosis,
            actions=actions,
            customer_reply=customer_reply,
            internal_report=report,
            validation=validation,
        )

    def _parse_issue(self, description: str, order_id: Optional[str]) -> Dict[str, Any]:
        oid = order_id or self._extract_order_id(description)
        issue_type = self._classify_issue(description)
        urgency = "high" if any(k in description for k in ["催", "投诉", "超时", "今天", "生鲜", "冷链", "赔付"]) else "medium"
        return {
            "order_id": oid,
            "issue_type": issue_type,
            "urgency": urgency,
            "raw_description": description,
            "customer_complaint": any(k in description for k in ["投诉", "催", "客户"]),
        }

    @staticmethod
    def _extract_order_id(text: str) -> Optional[str]:
        match = re.search(r"OD\d{6,}", text, flags=re.IGNORECASE)
        return match.group(0).upper() if match else None

    @staticmethod
    def _classify_issue(text: str) -> str:
        rules: List[Tuple[str, List[str]]] = [
            ("cold_chain_timeout", ["冷链", "生鲜", "温控", "保鲜"]),
            ("inventory_mismatch", ["库存", "有货", "缺货", "无法出库"]),
            ("warehouse_backlog", ["仓库", "积压", "出库慢", "待出库"]),
            ("address_exception", ["地址", "收件人", "电话", "无法联系"]),
            ("delivery_delay_risk", ["延迟", "送达", "超时", "今天", "承诺"]),
            ("carrier_delay", ["承运商", "线路", "派送", "中转"]),
            ("tracking_stagnation", ["轨迹", "未更新", "停留", "没有更新"]),
        ]
        for label, keywords in rules:
            if any(k in text for k in keywords):
                return label
        return "delivery_delay_risk"

    @staticmethod
    def _plan(parsed: Dict[str, Any]) -> List[str]:
        return [
            "查询订单基础信息",
            "查询物流轨迹",
            "查询库存与仓库负载",
            "查询承运商 SLA",
            "检索 SOP / 赔付规则 / 历史案例",
            "诊断异常原因",
            "生成处置方案与客服回复",
            "校验证据完整性",
        ]

    @staticmethod
    def _build_rag_query(parsed: Dict[str, Any], order: Dict[str, Any], sla: Dict[str, Any]) -> str:
        parts = [parsed.get("raw_description", ""), parsed.get("issue_type", "")]
        if order:
            parts.extend([order.get("status", ""), order.get("category", ""), order.get("route", "")])
        if sla:
            parts.extend(["SLA", "赔付", sla.get("route", "")])
        parts.extend(["物流 异常 处理 SOP 客服 回复 历史 案例"])
        return " ".join(parts)

    def _diagnose_and_decide(
        self,
        parsed: Dict[str, Any],
        order: Dict[str, Any],
        tracking: List[Dict[str, Any]],
        inventory: Dict[str, Any],
        warehouse: Dict[str, Any],
        sla: Dict[str, Any],
        cases: List[Dict[str, Any]],
        evidence: List[Evidence],
    ) -> Tuple[Diagnosis, List[ActionItem], str]:
        issue_type = parsed.get("issue_type", "delivery_delay_risk")
        risk_score = 0.25
        reasons: List[str] = []

        latest_event = tracking[-1] if tracking else {}
        promised = parse_datetime(order.get("promised_time", "")) if order else None
        latest_time = parse_datetime(latest_event.get("time", "")) if latest_event else None
        hours_since_update = 0.0
        if latest_time:
            hours_since_update = max((self.DEFAULT_NOW - latest_time).total_seconds() / 3600, 0)

        if hours_since_update >= 4:
            risk_score += 0.25
            reasons.append(f"物流轨迹已 {hours_since_update:.1f} 小时未更新")
        elif latest_event:
            reasons.append(f"最近轨迹节点为：{latest_event.get('location', '')}，事件：{latest_event.get('event', '')}")

        if promised:
            hours_to_promise = (promised - self.DEFAULT_NOW).total_seconds() / 3600
            if hours_to_promise <= 4:
                risk_score += 0.15
                reasons.append(f"距离承诺送达时间仅剩 {hours_to_promise:.1f} 小时")

        backlog_rate = self._to_float(warehouse.get("backlog_rate"), 0.0)
        if backlog_rate >= 0.75:
            risk_score += 0.2
            reasons.append(f"仓库/中转节点积压率较高：{backlog_rate:.0%}")

        delay_rate = self._to_float(sla.get("recent_delay_rate"), 0.0)
        if delay_rate >= 0.15:
            risk_score += 0.2
            reasons.append(f"承运商当前线路近 7 日延迟率偏高：{delay_rate:.1%}")

        available = self._to_int(inventory.get("available_qty"), 0)
        locked = self._to_int(inventory.get("locked_qty"), 0)
        if issue_type in {"inventory_mismatch", "warehouse_backlog"}:
            if available > 0 and locked > available * 0.5:
                reasons.append("库存可用量存在，但锁定库存比例较高，可能影响出库")
                risk_score += 0.2
            elif available <= 0:
                reasons.append("当前仓无可用库存，需要换仓或拆单")
                risk_score += 0.25

        if issue_type == "cold_chain_timeout":
            reasons.append("订单属于冷链/生鲜类，延误会放大客诉和赔付风险")
            risk_score += 0.25

        if not reasons:
            reasons.append("订单存在履约异常，但当前结构化数据不足，需要人工复核")
            risk_score += 0.1

        risk_level = "low"
        if risk_score >= 0.75:
            risk_level = "high"
        elif risk_score >= 0.5:
            risk_level = "medium"

        root_cause = "；".join(reasons[:4])
        confidence = min(0.95, 0.45 + 0.08 * len([r for r in [order, tracking, inventory, warehouse, sla, cases, evidence] if r]))
        diagnosis = Diagnosis(
            issue_type=issue_type,
            risk_level=risk_level,
            root_cause=root_cause,
            confidence=round(confidence, 2),
            need_human_review=risk_level == "high" or confidence < 0.65,
        )
        actions = self._build_actions(issue_type, risk_level, order, sla)
        customer_reply = self._build_customer_reply(issue_type, risk_level, order)

        # 使用 DeepSeek 基于工具结果和 RAG 证据生成诊断方案。
        # 如果没有配置 API Key，或者模型返回格式异常，则自动保留原来的规则结果。
        llm_result = generate_llm_solution(
            parsed=parsed,
            order=order,
            tracking=tracking,
            inventory=inventory,
            warehouse=warehouse,
            sla=sla,
            cases=cases,
            evidence=evidence,
        )

        if llm_result:
            try:
                diagnosis = Diagnosis(
                    issue_type=llm_result.get("issue_type", issue_type),
                    risk_level=llm_result.get("risk_level", risk_level),
                    root_cause=llm_result.get("root_cause", root_cause),
                    confidence=float(llm_result.get("confidence", confidence)),
                    need_human_review=bool(llm_result.get("need_human_review", diagnosis.need_human_review)),
                )

                actions = [
                              ActionItem(
                                  action=item.get("action", ""),
                                  owner=item.get("owner", "物流运营"),
                                  priority=item.get("priority", "medium"),
                              )
                              for item in llm_result.get("actions", [])
                              if item.get("action")
                          ] or actions

                customer_reply = llm_result.get("customer_reply", customer_reply)

            except Exception:
                pass

        return diagnosis, actions, customer_reply

    @staticmethod
    def _build_actions(issue_type: str, risk_level: str, order: Dict[str, Any], sla: Dict[str, Any]) -> List[ActionItem]:
        high = risk_level == "high"
        templates = {
            "delivery_delay_risk": [
                ("将订单标记为高优先级并通知承运商催派", "物流运营", "high" if high else "medium"),
                ("持续监控下一次轨迹更新时间，若超过 2 小时未更新则升级人工", "客服运营", "medium"),
                ("向客户发送延迟风险提醒并给出新的预计送达时间", "客服", "high" if high else "medium"),
            ],
            "carrier_delay": [
                ("联系承运商确认当前线路是否可加急", "承运商管理", "high"),
                ("评估同线路后续订单是否临时切换备用承运商", "物流运营", "medium"),
                ("记录承运商 SLA 风险，用于后续线路评分", "运营分析", "medium"),
            ],
            "warehouse_backlog": [
                ("检查仓库当前积压任务并提升该订单出库优先级", "仓库运营", "high"),
                ("评估是否从备用仓发货或拆单发货", "履约运营", "medium"),
                ("同步客服预计出库时间，避免重复催单", "客服", "medium"),
            ],
            "inventory_mismatch": [
                ("核对库存锁定状态并释放异常锁定库存", "仓库系统运营", "high"),
                ("若当前仓无可用库存，触发换仓发货流程", "履约运营", "high"),
                ("通知客户订单处理进度", "客服", "medium"),
            ],
            "tracking_stagnation": [
                ("要求承运商补传轨迹并确认实物位置", "承运商管理", "high"),
                ("超过 SLA 时间仍无轨迹时启动异常件排查", "物流运营", "high"),
                ("向客户解释轨迹延迟更新并承诺跟进", "客服", "medium"),
            ],
            "cold_chain_timeout": [
                ("立即确认冷链温控和预计到达时间", "冷链运营", "high"),
                ("若超出保鲜时限，按生鲜异常规则处理退款或补发", "客服", "high"),
                ("将该承运线路纳入冷链风险复盘", "运营分析", "medium"),
            ],
            "address_exception": [
                ("联系客户确认地址和电话是否准确", "客服", "high"),
                ("同步承运商更新派送信息", "物流运营", "medium"),
                ("若客户无法联系，按地址异常 SOP 暂停派送", "客服", "medium"),
            ],
        }
        selected = templates.get(issue_type, templates["delivery_delay_risk"])
        return [ActionItem(action=a, owner=o, priority=p) for a, o, p in selected]

    @staticmethod
    def _build_customer_reply(issue_type: str, risk_level: str, order: Dict[str, Any]) -> str:
        suffix = "我们已为您加急跟进，并会持续同步最新进展。"
        if risk_level == "high":
            suffix += "如超过承诺时间仍未送达，将按照平台规则为您处理补偿或后续方案。"
        if issue_type == "inventory_mismatch":
            return f"您好，您的订单正在核对库存和出库状态，{suffix}"
        if issue_type == "cold_chain_timeout":
            return f"您好，您的生鲜/冷链订单正在加急核查运输时效和商品状态，{suffix}"
        if issue_type == "tracking_stagnation":
            return f"您好，您的订单物流轨迹暂未及时更新，我们已联系承运商确认包裹位置，{suffix}"
        return f"您好，您的订单当前存在配送延迟风险，{suffix}"

    @staticmethod
    def _validate(diagnosis: Diagnosis, actions: List[ActionItem], evidence: List[Evidence], tool_results: List[ToolResult]) -> Dict[str, Any]:
        successful_tools = [r.tool_name for r in tool_results if r.success]
        problems: List[str] = []
        if not evidence:
            problems.append("缺少 RAG 文档证据")
        if len(successful_tools) < 3:
            problems.append("工具调用成功数量不足")
        if not actions:
            problems.append("缺少处置动作")
        if diagnosis.confidence < 0.65:
            problems.append("诊断置信度偏低")
        return {
            "pass": not problems,
            "problems": problems,
            "successful_tools": successful_tools,
            "evidence_count": len(evidence),
            "need_human_review": diagnosis.need_human_review or bool(problems),
        }

    @staticmethod
    def _build_report(
        order_id: str,
        parsed: Dict[str, Any],
        order: Dict[str, Any],
        tracking: List[Dict[str, Any]],
        warehouse: Dict[str, Any],
        sla: Dict[str, Any],
        diagnosis: Diagnosis,
        actions: List[ActionItem],
        evidence: List[Evidence],
        customer_reply: str,
    ) -> str:
        latest_event = tracking[-1] if tracking else {}
        action_text = "\n".join([f"{idx+1}. [{a.priority}] {a.action}（负责人：{a.owner}）" for idx, a in enumerate(actions)])
        evidence_text = "\n".join([f"- {e.source}: {e.content[:120].replace(chr(10), ' ')}..." for e in evidence]) or "- 暂无"
        return f"""# 物流异常处置报告

## 订单信息
- 订单号：{order_id}
- 异常类型：{diagnosis.issue_type}
- 风险等级：{diagnosis.risk_level}
- 订单状态：{order.get('status', '未知')}
- 当前节点：{latest_event.get('location', '未知')}
- 承运商：{order.get('carrier_id', '未知')}
- 线路：{order.get('route', '未知')}

## 诊断结论
{diagnosis.root_cause}

诊断置信度：{diagnosis.confidence}

## 建议动作
{action_text}

## 客服回复建议
{customer_reply}

## 关键证据
{evidence_text}
"""

    @staticmethod
    def _to_float(value: Any, default: float = 0.0) -> float:
        try:
            return float(value)
        except Exception:
            return default

    @staticmethod
    def _to_int(value: Any, default: int = 0) -> int:
        try:
            return int(float(value))
        except Exception:
            return default
