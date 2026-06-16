from __future__ import annotations

from pathlib import Path

from logiflow_agent import LogiFlowAgent

ROOT = Path(__file__).resolve().parent  #找到当前 run_demo.py 所在的文件夹
agent = LogiFlowAgent(data_dir=ROOT / "data", docs_dir=ROOT / "data/docs")

text = "订单 OD202604180089 承诺今天 18:00 前送达，但现在物流轨迹显示还在杭州中转中心，客户已经催单，请判断原因并给出处置方案。"
result = agent.run(text)
print(result.internal_report)
print("\n结构化输出：")
print(result.model_dump_json(indent=2))

output_dir = ROOT / "examples"
output_dir.mkdir(exist_ok=True)

(output_dir / "sample_result.json").write_text(
    result.model_dump_json(indent=2),
    encoding="utf-8"
)

print(f"示例结果已保存到：{output_dir / 'sample_result.json'}")
