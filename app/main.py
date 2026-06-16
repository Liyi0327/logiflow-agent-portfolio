from __future__ import annotations

from fastapi import FastAPI

from logiflow_agent import LogiFlowAgent, IssueRequest, AgentResult
from logiflow_agent.evaluator import evaluate

app = FastAPI(title="LogiFlow Agent", version="0.1.0")
agent = LogiFlowAgent(data_dir="data", docs_dir="data/docs")


@app.get("/health")
def health():
    return {"status": "ok", "service": "LogiFlow Agent"}


@app.post("/analyze", response_model=AgentResult)
def analyze(request: IssueRequest):
    return agent.run(description=request.description, order_id=request.order_id)


@app.get("/eval")
def run_eval():
    return evaluate(data_dir="data", docs_dir="data/docs").model_dump()
