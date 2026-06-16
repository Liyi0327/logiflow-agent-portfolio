from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List

from .agent import LogiFlowAgent
from .schemas import EvalResult


def evaluate(eval_csv: str | Path = "data/eval_set/logistics_eval.csv", data_dir: str | Path = "data", docs_dir: str | Path = "data/docs") -> EvalResult:
    eval_csv = Path(eval_csv)
    agent = LogiFlowAgent(data_dir=data_dir, docs_dir=docs_dir)
    rows: List[Dict[str, str]] = []
    with eval_csv.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    detail: List[Dict[str, Any]] = []
    correct = 0
    json_valid = 0
    evidence_count = 0

    for row in rows:
        result = agent.run(description=row["description"], order_id=row.get("order_id") or None)
        predicted = result.diagnosis.issue_type
        expected = row.get("expected_issue_type")
        is_correct = predicted == expected
        correct += int(is_correct)
        json_valid += 1  # Pydantic model successfully created
        evidence_count += len(result.retrieved_evidence)
        detail.append(
            {
                "order_id": result.order_id,
                "expected_issue_type": expected,
                "predicted_issue_type": predicted,
                "correct": is_correct,
                "risk_level": result.diagnosis.risk_level,
                "evidence_count": len(result.retrieved_evidence),
            }
        )

    total = max(len(rows), 1)
    return EvalResult(
        total=len(rows),
        issue_type_accuracy=round(correct / total, 4),
        json_valid_rate=round(json_valid / total, 4),
        average_evidence_count=round(evidence_count / total, 2),
        detail=detail,
    )
