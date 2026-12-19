"""零依赖 SVG 柱状图生成器。"""

from __future__ import annotations

import csv
from html import escape
from pathlib import Path

BAR_FILL = "#5f8d6e"
MARKER_STROKE = "#a2493f"
TEXT_MAIN = "#2f3b33"
TEXT_SUB = "#6c7570"
GRID = "#d7dcd7"


def bar_chart(
    out: Path,
    title: str,
    unit: str,
    labels: list[str],
    values: list[float],
    markers: list[float] | None = None,
) -> None:
    w, h = 980, 460
    left, right, top, bottom = 190, 60, 80, 80
    plot_w = w - left - right
    plot_h = h - top - bottom

    mx = max(values) if values else 0.0
    if markers:
        mx = max(mx, max(markers))
    mx = nice_ceil(mx * 1.12)

    n = len(labels)
    slot = plot_w / n
    bar_w = min(100, slot * 0.55)

    parts: list[str] = []
    parts.append('<?xml version="1.0" encoding="UTF-8"?>')
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" font-family="Segoe UI, Arial, sans-serif">'
    )
    parts.append(
        f'<text x="{w // 2}" y="38" text-anchor="middle" font-size="19" '
        f'fill="{TEXT_MAIN}" font-weight="600">{escape(title)}</text>'
    )

    ticks = 5
    for i in range(ticks + 1):
        frac = i / ticks
        y = top + int(plot_h * (1 - frac))
        parts.append(
            f'<line x1="{left}" y1="{y}" x2="{w - right}" y2="{y}" '
            f'stroke="{GRID}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{y + 5}" text-anchor="end" font-size="13" '
            f'fill="{TEXT_SUB}">{fmt(mx * frac)}</text>'
        )

    for i in range(n):
        cx = left + slot * (i + 0.5)
        v = values[i]
        bar_h = int(plot_h * (v / mx))
        y = top + plot_h - bar_h
        x = int(cx - bar_w / 2)
        parts.append(
            f'<rect x="{x}" y="{y}" width="{int(bar_w)}" height="{max(bar_h, 1)}" '
            f'rx="4" fill="{BAR_FILL}"/>'
        )
        parts.append(
            f'<text x="{int(cx)}" y="{y - 8}" text-anchor="middle" font-size="14" '
            f'font-weight="600" fill="{TEXT_MAIN}">{fmt(v)}</text>'
        )
        if markers and markers[i] > 0 and markers[i] <= mx:
            my = top + int(plot_h * (1 - markers[i] / mx))
            parts.append(
                f'<line x1="{x}" y1="{my}" x2="{x + int(bar_w)}" y2="{my}" '
                f'stroke="{MARKER_STROKE}" stroke-width="2.5" stroke-dasharray="6 3"/>'
            )
            parts.append(
                f'<text x="{x + int(bar_w) + 4}" y="{my + 4}" font-size="11" '
                f'fill="{MARKER_STROKE}">P95</text>'
            )
        lab = labels[i]
        line1, _, line2 = lab.partition("_")
        ty = top + plot_h + 24
        parts.append(
            f'<text x="{int(cx)}" y="{ty}" text-anchor="middle" font-size="14" '
            f'fill="{TEXT_MAIN}">{escape(line1)}</text>'
        )
        if line2:
            parts.append(
                f'<text x="{int(cx)}" y="{ty + 18}" text-anchor="middle" font-size="14" '
                f'fill="{TEXT_MAIN}">{escape(line2)}</text>'
            )

    parts.append(
        f'<text x="{left + plot_w // 2}" y="{h - 10}" text-anchor="middle" '
        f'font-size="12" fill="{TEXT_SUB}">{escape(unit)}</text>'
    )
    parts.append("</svg>")
    out.write_text("\n".join(parts) + "\n", encoding="utf-8")


def charts_from_summary(results_dir: Path = Path("results")) -> None:
    summary = results_dir / "summary.csv"
    if not summary.exists():
        raise FileNotFoundError("results/summary.csv not found; run benchmark first")

    labels: list[str] = []
    mean: list[float] = []
    p95: list[float] = []
    speedup: list[float] = []
    tokens: list[float] = []
    with summary.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            labels.append(row["strategy"])
            mean.append(float(row["mean_wall_ms"]))
            p95.append(float(row["p95_wall_ms"]))
            speedup.append(float(row["speedup_vs_baseline"]))
            tokens.append(float(row["mean_tokens_in"]))

    bar_chart(results_dir / "latency_by_strategy.svg",
              "Mean end-to-end latency by strategy (P95 dashed)",
              "strategy - lower is better", labels, mean, p95)
    bar_chart(results_dir / "speedup_by_strategy.svg",
              "Speedup vs baseline_serial",
              "strategy - higher is better (x)", labels, speedup)
    bar_chart(results_dir / "tokens_by_strategy.svg",
              "Mean input tokens per task",
              "strategy - lower is better (tokens)", labels, tokens)
    print("charts written: results/latency_by_strategy.svg, "
          "results/speedup_by_strategy.svg, results/tokens_by_strategy.svg")


def fmt(v: float) -> str:
    if v >= 100:
        return f"{v:.0f}"
    if v >= 10:
        return f"{v:.1f}"
    return f"{v:.2f}"


def nice_ceil(v: float) -> float:
    if v <= 0:
        return 1.0
    import math

    mag = 10 ** math.floor(math.log10(v))
    norm = v / mag
    nice = 1 if norm <= 1 else 2 if norm <= 2 else 5 if norm <= 5 else 10
    return nice * mag
