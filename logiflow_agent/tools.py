from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


class DataStore:
    """CSV-backed mock OMS/WMS/TMS data store."""

    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)
        self.orders = self._read_csv("orders.csv")
        self.tracking = self._read_csv("tracking_events.csv")
        self.inventory = self._read_csv("inventory.csv")
        self.warehouse_status = self._read_csv("warehouse_status.csv")
        self.carrier_sla = self._read_csv("carrier_sla.csv")
        self.cases = self._read_csv("cases.csv")

    def _read_csv(self, filename: str) -> List[Dict[str, str]]:
        path = self.data_dir / filename
        if not path.exists():
            return []
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    @staticmethod
    def _first(rows: List[Dict[str, str]], **conditions: str) -> Optional[Dict[str, str]]:
        for row in rows:
            if all(row.get(k) == v for k, v in conditions.items()):
                return dict(row)
        return None

    def query_order_info(self, order_id: str) -> Dict[str, Any]:
        row = self._first(self.orders, order_id=order_id)
        return row or {}

    def query_tracking_events(self, order_id: str) -> List[Dict[str, Any]]:
        rows = [dict(row) for row in self.tracking if row.get("order_id") == order_id]
        return sorted(rows, key=lambda row: row.get("time", ""))

    def query_inventory_status(self, sku_id: str, warehouse_id: str) -> Dict[str, Any]:
        row = self._first(self.inventory, sku_id=sku_id, warehouse_id=warehouse_id)
        return row or {}

    def query_warehouse_load(self, warehouse_id: str) -> Dict[str, Any]:
        row = self._first(self.warehouse_status, warehouse_id=warehouse_id)
        return row or {}

    def query_carrier_sla(self, carrier_id: str, route: str) -> Dict[str, Any]:
        row = self._first(self.carrier_sla, carrier_id=carrier_id, route=route)
        return row or {}

    def query_similar_cases(self, issue_type: str, limit: int = 3) -> List[Dict[str, Any]]:
        rows = [dict(row) for row in self.cases if row.get("issue_type") == issue_type]
        return rows[:limit]

    @staticmethod
    def calculate_compensation(order_value: float, delay_hours: float) -> Dict[str, Any]:
        if delay_hours < 1:
            amount = 0.0
            policy = "未超过 1 小时，不触发补偿"
        elif delay_hours < 4:
            amount = min(order_value * 0.05, 20)
            policy = "轻微延误，按订单金额 5% 补偿，上限 20 元"
        else:
            amount = min(order_value * 0.1, 50)
            policy = "明显延误，按订单金额 10% 补偿，上限 50 元"
        return {"amount": round(amount, 2), "policy": policy, "delay_hours": round(delay_hours, 2)}


def parse_datetime(value: str) -> Optional[datetime]:
    for fmt in ["%Y-%m-%d %H:%M", "%Y/%m/%d %H:%M"]:
        try:
            return datetime.strptime(value, fmt)
        except Exception:
            pass
    return None
