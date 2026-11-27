"""Tool registry: the menu the agent generator picks from.

Each tool declares
- a JSON-ish argument schema (shown to the agent's LLM so it can call the tool),
- `requires`: hard preconditions checked deterministically (e.g. CSV lookup needs a CSV file),
- `signals`: phrases in the requirements that justify attaching it.

Tool selection is therefore not left to the LLM alone - see generator/tool_selector.py.
"""
from __future__ import annotations

import ast
import json
import logging
import operator
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger(__name__)


@dataclass
class ToolContext:
    documents_dir: Path
    config: dict[str, Any] = field(default_factory=dict)


@dataclass
class Tool:
    name: str
    description: str
    args_schema: dict[str, str]
    signals: list[str]
    requires: list[str]
    fn: Callable[[dict[str, Any], ToolContext], Any]

    def run(self, args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
        try:
            return {"ok": True, "result": self.fn(args or {}, ctx)}
        except Exception as exc:  # noqa: BLE001 - tool errors are returned to the agent, not raised
            log.info("Tool %s failed: %s", self.name, exc)
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    def prompt_spec(self) -> str:
        return f"- {self.name}: {self.description}\n  args: {json.dumps(self.args_schema)}"


# ---------------------------------------------------------------------------
# calculator: safe arithmetic via AST whitelist (no eval)
# ---------------------------------------------------------------------------
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Pow: operator.pow, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}
_FUNCS = {"round": round, "min": min, "max": max, "abs": abs, "sum": lambda *a: sum(a)}


def safe_eval(expr: str) -> float:
    if len(expr) > 300:
        raise ValueError("expression too long")
    import re

    expr = re.sub(r"(?<=\d),(?=\d{3}\b)", "", expr)  # 1,250.50 -> 1250.50
    expr = expr.replace("×", "*").replace("^", "**").replace("%", "/100")

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            if isinstance(node.op, ast.Pow) and abs(ev(node.right)) > 100:
                raise ValueError("exponent too large")
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise ValueError(f"unsupported expression element: {ast.dump(node)[:60]}")

    return ev(ast.parse(expr.strip(), mode="eval"))


def _calculator(args: dict, ctx: ToolContext) -> dict:
    expr = str(args.get("expression", "")).strip()
    if not expr:
        raise ValueError("missing 'expression'")
    val = safe_eval(expr)
    if isinstance(val, float):
        val = round(val, 6)
    return {"expression": expr, "value": val}


# ---------------------------------------------------------------------------
# csv_lookup: exact/substring row search over the agent's CSV documents
# ---------------------------------------------------------------------------
def _csv_lookup(args: dict, ctx: ToolContext) -> dict:
    import pandas as pd

    query = str(args.get("query", "")).strip().lower()
    column = str(args.get("column", "") or "").strip()
    limit = int(args.get("limit", 5) or 5)
    files = ctx.config.get("files") or [p.name for p in ctx.documents_dir.glob("*.csv")]
    wanted = args.get("file")
    if wanted:
        files = [f for f in files if f == wanted] or files
    if not query:
        raise ValueError("missing 'query'")
    terms = [t for t in query.split() if t]
    matches = []
    for fname in files:
        path = ctx.documents_dir / fname
        if not path.is_file():
            continue
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        cols = [c for c in df.columns if column and c.lower() == column.lower()] or list(df.columns)
        hay = df[cols].astype(str).agg(" ".join, axis=1).str.lower()
        mask = hay.apply(lambda h: all(t in h for t in terms))
        for _, row in df[mask].head(limit).iterrows():
            matches.append({"file": fname, **row.to_dict()})
        if len(matches) >= limit:
            break
    return {"query": query, "count": len(matches), "rows": matches[:limit],
            "columns_available": {f: list(pd.read_csv(ctx.documents_dir / f, nrows=0).columns) for f in files if (ctx.documents_dir / f).is_file()}}


# ---------------------------------------------------------------------------
# weather: Open-Meteo (keyless public HTTP API)
# ---------------------------------------------------------------------------
def _http_json(url: str, timeout: float = 10) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _weather(args: dict, ctx: ToolContext) -> dict:
    loc = str(args.get("location", "")).strip()
    if not loc:
        raise ValueError("missing 'location'")
    geo = _http_json("https://geocoding-api.open-meteo.com/v1/search?" + urllib.parse.urlencode({"name": loc, "count": 1}))
    if not geo.get("results"):
        raise ValueError(f"location '{loc}' not found")
    g = geo["results"][0]
    q = urllib.parse.urlencode({
        "latitude": g["latitude"], "longitude": g["longitude"],
        "current": "temperature_2m,wind_speed_10m,weather_code",
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max",
        "forecast_days": 3, "timezone": "auto",
    })
    data = _http_json("https://api.open-meteo.com/v1/forecast?" + q)
    return {"location": f"{g.get('name')}, {g.get('country', '')}", "current": data.get("current"), "daily": data.get("daily")}


# ---------------------------------------------------------------------------
# current_date
# ---------------------------------------------------------------------------
def _current_date(args: dict, ctx: ToolContext) -> dict:
    now = datetime.now().astimezone()
    return {"date": now.date().isoformat(), "weekday": now.strftime("%A"), "time": now.strftime("%H:%M"), "tz": str(now.tzinfo)}


REGISTRY: dict[str, Tool] = {
    "csv_lookup": Tool(
        name="csv_lookup",
        description="Find exact rows in the agent's CSV data (catalogues, price lists, inventories). "
        "Use for part numbers, prices, stock, lead times or any field lookup.",
        args_schema={"query": "words that must all appear in the row", "column": "optional column to restrict search", "limit": "max rows (default 5)"},
        signals=["catalog", "catalogue", "part number", "sku", "inventory", "stock", "price list", "lookup", "table", "spreadsheet", "csv", "lead time", "quantity"],
        requires=["csv_file"],
        fn=_csv_lookup,
    ),
    "calculator": Tool(
        name="calculator",
        description="Evaluate an arithmetic expression exactly (totals, unit price x quantity, discounts, day counts, pro-rata).",
        args_schema={"expression": "arithmetic expression, e.g. '12 * 450.5 * 0.95'"},
        signals=["cost", "total", "price", "calculate", "compute", "quote", "discount", "budget", "how many", "pro-rata", "pro rata", "accrual", "sum", "quantity", "multiply"],
        requires=[],
        fn=_calculator,
    ),
    "weather": Tool(
        name="weather",
        description="Current conditions and 3-day forecast for a named place via the Open-Meteo public API.",
        args_schema={"location": "city or port name"},
        signals=["weather", "forecast", "temperature", "wind", "rain", "storm", "sea state", "climate conditions"],
        requires=["network"],
        fn=_weather,
    ),
    "current_date": Tool(
        name="current_date",
        description="Today's date and weekday. Use when the answer depends on today (deadlines, notice periods, 'how many days until').",
        args_schema={},
        signals=["today", "current date", "deadline", "how many days", "days until", "due date", "expiry", "expire", "notice period", "this week", "this month", "date"],
        requires=[],
        fn=_current_date,
    ),
}


def get_tool(name: str) -> Tool:
    if name not in REGISTRY:
        raise KeyError(f"Unknown tool '{name}'. Available: {sorted(REGISTRY)}")
    return REGISTRY[name]
