from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


def _get_client() -> Optional[OpenAI]:
    api_key = os.getenv("DEEPSEEK_API_KEY")
    base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

    if not api_key:
        return None

    return OpenAI(
        api_key=api_key,
        base_url=base_url,
    )


def _extract_json(text: str) -> Optional[Dict[str, Any]]:
    """
    尽量从大模型输出中提取 JSON。
    防止模型偶尔返回 markdown 代码块。
    """
    text = text.strip()

    if text.startswith("```"):
        text = re.sub(r"^```json", "", text)
        text = re.sub(r"^```", "", text)
        text = re.sub(r"```$", "", text)
        text = text.strip()

    try:
        return json.loads(text)
    except Exception:
        pass

    match = re.search(r"\{.*\}", text, flags=re.S)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            return None

    return None


def generate_llm_solution(
    parsed: Dict[str, Any],
    order: Dict[str, Any],
    tracking: List[Dict[str, Any]],
    inventory: Dict[str, Any],
    warehouse: Dict[str, Any],
    sla: Dict[str, Any],
    cases: List[Dict[str, Any]],
    evidence: List[Any],
) -> Optional[Dict[str, Any]]:
    """
    使用 DeepSeek 基于工具结果和 RAG 证据生成诊断方案。
    如果没有配置 API Key，则返回 None，系统会自动走原来的规则逻辑。
    """

    client = _get_client()
    if client is None:
        return None

    print("DeepSeek 已调用")

    model = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash")

    evidence_text = []
    for item in evidence[:5]:
        evidence_text.append(
            {
                "source": getattr(item, "source", ""),
                "content": getattr(item, "content", "")[:500],
                "score": getattr(item, "score", 0),
            }
        )

    system_prompt = """
你是一个物流履约异常诊断 Agent，负责根据订单数据、物流轨迹、仓库状态、承运商 SLA、历史案例和 SOP 证据，生成可执行的异常处置方案。

要求：
1. 不要编造不存在的数据。
2. 所有判断必须基于给定的工具结果或 RAG 证据。
3. 输出必须是严格 JSON，不要输出 markdown。
4. 风险等级只能是 low、medium、high。
5. need_human_review 必须是 true 或 false。
6. actions 至少给出 3 条。
"""

    user_prompt = {
        "task": "请基于以下物流异常数据，生成诊断结论、处置动作和客服回复。",
        "parsed_issue": parsed,
        "tool_data": {
            "order": order,
            "tracking": tracking,
            "inventory": inventory,
            "warehouse": warehouse,
            "carrier_sla": sla,
            "similar_cases": cases,
        },
        "rag_evidence": evidence_text,
        "output_schema": {
            "issue_type": "异常类型，例如 delivery_delay_risk",
            "risk_level": "low / medium / high",
            "root_cause": "异常原因，必须结合证据",
            "confidence": "0到1之间的小数",
            "need_human_review": "true或false",
            "actions": [
                {
                    "action": "具体处置动作",
                    "owner": "负责人角色",
                    "priority": "low / medium / high"
                }
            ],
            "customer_reply": "面向客户的回复话术"
        }
    }

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": json.dumps(user_prompt, ensure_ascii=False)
            },
        ],
        temperature=0.2,
        stream=False,
    )

    content = response.choices[0].message.content
    return _extract_json(content)