from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class IssueRequest(BaseModel):
    """User request for logistics exception analysis."""

    description: str = Field(..., description="Natural language logistics exception description")
    order_id: Optional[str] = Field(default=None, description="Order id, e.g. OD202604180089")


class AgentStep(BaseModel):
    name: str
    status: str = "done"
    detail: str = ""


class Evidence(BaseModel):
    source: str
    content: str
    score: float = 0.0


class ToolResult(BaseModel):
    tool_name: str
    success: bool
    data: Dict[str, Any] = Field(default_factory=dict)
    message: str = ""


class ActionItem(BaseModel):
    action: str
    owner: str = "物流运营"
    priority: str = "medium"


class Diagnosis(BaseModel):
    issue_type: str
    risk_level: str
    root_cause: str
    confidence: float
    need_human_review: bool


class AgentResult(BaseModel):
    order_id: str
    parsed_issue: Dict[str, Any]
    steps: List[AgentStep]
    tool_results: List[ToolResult]
    retrieved_evidence: List[Evidence]
    diagnosis: Diagnosis
    actions: List[ActionItem]
    customer_reply: str
    internal_report: str
    validation: Dict[str, Any]


class EvalResult(BaseModel):
    total: int
    issue_type_accuracy: float
    json_valid_rate: float
    average_evidence_count: float
    detail: List[Dict[str, Any]]
