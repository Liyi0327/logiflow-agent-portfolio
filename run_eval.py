from __future__ import annotations

from pathlib import Path

from logiflow_agent.evaluator import evaluate

ROOT = Path(__file__).resolve().parent
result = evaluate(eval_csv=ROOT / "data/eval_set/logistics_eval.csv", data_dir=ROOT / "data", docs_dir=ROOT / "data/docs")
print(result.model_dump_json(indent=2))
