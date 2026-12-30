"""Creates the Grafana dashboard file. Easier to read and change than 500 lines of JSON.

Run: uv run python -m monitoring.build_dashboard
"""

import json
from pathlib import Path

FILE = Path(__file__).parent / "grafana" / "dashboards" / "semantic-cache.json"
DATASOURCE = {"type": "prometheus", "uid": "prometheus"}
R = "$__range"  # the time span selected in the dashboard
I = "$__rate_interval"

# One fixed colour per result, so it looks the same in every chart. The order matters too:
# neighbours in the stacked chart were checked to look different to colour-blind people.
COLOURS = {
    "exact_hit": "#338ced",
    "semantic_hit": "#e76624",
    "coalesced": "#00a888",
    "miss": "#d28e05",
    "bypass": "#e24d8b",
    "unavailable": "#9b7ae8",
    "error": "#eb6263",
}
HITS = "exact_hit|semantic_hit"
WITHOUT_LLM = HITS + "|coalesced"


def panel(
    kind,
    title,
    description,
    queries,
    x,
    y,
    w,
    h,
    unit,
    options=None,
    custom=None,
    **more,
):
    return {
        "type": kind,
        "title": title,
        "description": description,
        "datasource": DATASOURCE,
        "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "targets": [
            {
                "refId": chr(65 + i),
                "expr": expr,
                "legendFormat": name,
                "datasource": DATASOURCE,
            }
            for i, (expr, name) in enumerate(queries)
        ],
        "options": options or {},
        "fieldConfig": {
            "defaults": {"unit": unit, "custom": custom or {}, **more},
            "overrides": [
                {
                    "matcher": {"id": "byName", "options": name},
                    "properties": [
                        {
                            "id": "color",
                            "value": {"mode": "fixed", "fixedColor": colour},
                        }
                    ],
                }
                for name, colour in COLOURS.items()
            ],
        },
    }


def tile(title, description, expr, x, unit, decimals=None):
    return panel(
        "stat", title, description, [(expr, "")], x, 0, 4, 4, unit,
        options={
            "reduceOptions": {"calcs": ["lastNotNull"]},
            "colorMode": "none",
            "graphMode": "none",
        },
        decimals=decimals,
        noValue="no data",
    )  # fmt: skip


def chart(title, description, queries, x, y, unit, stacked=False, width=12, **more):
    custom = {
        "lineWidth": 0 if stacked else 2,
        "fillOpacity": 85 if stacked else 0,
        "drawStyle": "bars" if stacked else "line",
        "barWidthFactor": 0.8,
        "showPoints": "never",
        "stacking": {"mode": "normal" if stacked else "none"},
    }
    options = {
        "legend": {"displayMode": "list", "placement": "bottom"},
        "tooltip": {"mode": "multi", "sort": "desc"},
    }
    return panel(
        "timeseries",
        title,
        description,
        queries,
        x,
        y,
        width,
        8,
        unit,
        options,
        custom,
        **more,
    )


def total(status):
    return f'sum(increase(chat_requests_total{{status=~"{status}"}}[{R}]))'


def quantile(q, metric, group, selector=""):
    rate = f"sum by (le, {group}) (rate({metric}_bucket{{{selector}}}[{I}]))"
    # ">= 0" removes results without any requests, which have no percentile.
    return f"histogram_quantile({q}, {rate}) >= 0"


PANELS = [
    tile("Hit rate", "Exact and semantic hits as a share of all requests",
         f"{total(HITS)} / {total('.+')}", 0, "percentunit", 1),
    tile("No LLM call", "Answered without calling the LLM: hits plus shared (coalesced)",
         f"{total(WITHOUT_LLM)} / {total('.+')}", 4, "percentunit", 1),
    tile("Requests", "All chat requests in the selected time", total(".+"), 8, "short", 0),
    tile("Saved", "LLM cost avoided by the cache",
         f"sum(increase(cache_saved_usd_total[{R}]))", 12, "currencyUSD"),
    tile("Spent", "LLM cost paid", f"sum(increase(llm_cost_usd_total[{R}]))", 16, "currencyUSD"),
    tile("Redis pause", "1 = the circuit breaker is open and the cache is not used",
         "max(redis_paused)", 20, "short", 0),
    chart("Requests by result", "How each request was answered",
          [(f'sum(rate(chat_requests_total{{status="{s}"}}[{I}])) > 0', s) for s in COLOURS],
          0, 4, "reqps", stacked=True),
    chart("Hit rate over time", "Exact and semantic hits as a share of all requests",
          [(f'sum(rate(chat_requests_total{{status=~"{HITS}"}}[{I}]))' +
            f" / sum(rate(chat_requests_total[{I}]))", "hit rate")],
          12, 4, "percentunit", min=0, max=1),
    chart("Typical latency (p50) by result", "Half of the requests are faster than this. Log scale",
          [(quantile(0.5, "chat_latency_seconds", "status"), "{{status}}")], 0, 12, "s"),
    chart("Slow requests (p95) by result", "95% of the requests are faster than this. Log scale",
          [(quantile(0.95, "chat_latency_seconds", "status"), "{{status}}")], 12, 12, "s"),
    chart("Time per step (p50)", "Where the gateway spends its time. Log scale",
          [(quantile(0.5, "stage_seconds", "stage"), "{{stage}}")], 0, 20, "s", width=8),
    chart("Verifier decisions", "Similar questions that were accepted or rejected",
          [(f"sum by (result) (rate(verifications_total[{I}]))", "{{result}}")],
          8, 20, "ops", width=8),
    chart("Why questions skip the cache", "Decisions of the cache policy",
          [(f"sum by (reason) (rate(cache_bypasses_total[{I}]))", "{{reason}}")],
          16, 20, "ops", width=8),
]  # fmt: skip


def main() -> None:
    for number, item in enumerate(PANELS, 1):
        item["id"] = number
        if "Log scale" in item["description"]:
            # 1 ms and 1 s in one chart: on a normal scale the cache would look like zero.
            item["fieldConfig"]["defaults"]["custom"]["scaleDistribution"] = {
                "type": "log",
                "log": 10,
            }
    dashboard = {
        "uid": "semantic-cache",
        "title": "Semantic cache",
        "timezone": "browser",
        "refresh": "5s",
        "time": {"from": "now-15m", "to": "now"},
        "schemaVersion": 41,
        "panels": PANELS,
    }
    FILE.write_text(
        json.dumps(dashboard, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"Wrote {FILE}")


if __name__ == "__main__":
    main()
