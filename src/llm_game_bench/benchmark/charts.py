"""Publication-grade SVG + high-DPI PNG benchmark charts (zero extra dependencies)."""

from __future__ import annotations

import html
import math
import os
from collections import defaultdict
from pathlib import Path

from llm_game_bench.benchmark.metrics import AgentBenchmarkAggregate, aggregate_summaries
from llm_game_bench.core.types import RunSummary

# Modern dark-slate theme matching the desktop workbench (looks crisp on both GitHub light & dark)
_BG = "#0F172A"
_PANEL = "#1E293B"
_BORDER = "#334155"
_GRID = "#263449"
_TEXT = "#F8FAFC"
_MUTED = "#94A3B8"
_SUBTLE = "#64748B"

_MODE_ORDER: tuple[str, ...] = ("text", "json", "image")
_MODE_COLORS: dict[str, str] = {
    "text": "#38BDF8",   # sky-400
    "json": "#F59E0B",   # amber-500
    "image": "#A78BFA",  # violet-400
}
_MODEL_PALETTE: tuple[str, ...] = (
    "#38BDF8",  # sky
    "#4ADE80",  # green
    "#F59E0B",  # amber
    "#A78BFA",  # violet
    "#FB7185",  # rose
    "#2DD4BF",  # teal
    "#F97316",  # orange
    "#E879F9",  # fuchsia
    "#FACC15",  # yellow
    "#60A5FA",  # blue
    "#34D399",  # emerald
    "#F472B6",  # pink
)

_FONT = "Segoe UI"
_FONTS_LOADED = False


def _ensure_qt_fonts() -> None:
    global _FONTS_LOADED
    if _FONTS_LOADED:
        return
    _FONTS_LOADED = True
    try:
        from PySide6.QtGui import QFontDatabase

        font_dirs = [
            Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts",
            Path("/usr/share/fonts/truetype/dejavu"),
            Path("/System/Library/Fonts"),
        ]
        candidates = (
            "segoeui.ttf",
            "segoeuib.ttf",
            "seguisb.ttf",
            "arial.ttf",
            "arialbd.ttf",
            "DejaVuSans.ttf",
            "DejaVuSans-Bold.ttf",
        )
        for directory in font_dirs:
            if not directory.is_dir():
                continue
            for filename in candidates:
                font_path = directory / filename
                if font_path.is_file():
                    QFontDatabase.addApplicationFont(str(font_path))
    except Exception:
        pass


def _esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def _short_agent_name(agent: str) -> str:
    return agent.removesuffix("-openrouter")


def _fmt_score(val: float) -> str:
    if val >= 10_000:
        return f"{val / 1000:.1f}k"
    return f"{val:,.0f}"


def _fmt_usd_short(val: float) -> str:
    if val <= 0.0:
        return "$0"
    if val < 0.001:
        return f"${val:.5f}"
    if val < 0.01:
        return f"${val:.4f}"
    return f"${val:.3f}"


def _nice_max(val: float) -> float:
    if val <= 0:
        return 100.0
    exp = 10 ** math.floor(math.log10(val))
    frac = val / exp
    for step in (1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0):
        if frac <= step:
            return step * exp
    return 10.0 * exp


def _svg_wrap(width: int, height: int, body: list[str]) -> str:
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        f'  <rect x="0" y="0" width="{width}" height="{height}" rx="14" fill="{_BG}" '
        f'stroke="{_BORDER}" stroke-width="1.5"/>',
        *body,
        "</svg>\n",
    ]
    return "\n".join(parts)


def _render_svg_to_png(svg_text: str, png_path: Path, *, scale: float = 2.0) -> bool:
    """Render an SVG string into a crisp high-DPI PNG via PySide6.QtSvg (if available)."""
    try:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QByteArray, QRectF
        from PySide6.QtGui import QGuiApplication, QImage, QPainter
        from PySide6.QtSvg import QSvgRenderer

        app = QGuiApplication.instance()
        if app is None:
            try:
                from PySide6.QtWidgets import QApplication

                app = QApplication([])
            except Exception:
                app = QGuiApplication([])
        _ensure_qt_fonts()

        renderer = QSvgRenderer(QByteArray(svg_text.encode("utf-8")))
        if not renderer.isValid():
            return False
        size = renderer.defaultSize()
        w = max(1, int(round(size.width() * scale)))
        h = max(1, int(round(size.height() * scale)))
        img = QImage(w, h, QImage.Format.Format_ARGB32)
        img.fill(0)
        painter = QPainter(img)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        renderer.render(painter, QRectF(0, 0, w, h))
        painter.end()
        return bool(img.save(str(png_path), "PNG"))
    except Exception:
        return False


def _split_model_and_baseline_aggregates(
    aggregates: list[AgentBenchmarkAggregate],
) -> tuple[list[AgentBenchmarkAggregate], dict[str, AgentBenchmarkAggregate]]:
    models: list[AgentBenchmarkAggregate] = []
    baselines: dict[str, AgentBenchmarkAggregate] = {}
    for a in aggregates:
        if a.observation_mode is None and a.model is None:
            baselines[a.agent] = a
        else:
            models.append(a)
    return models, baselines


def _compute_pareto_frontier(
    points: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Return non-dominated points maximizing y while minimizing x, sorted by x asc."""
    if not points:
        return []
    ordered = sorted(points, key=lambda pt: (pt[0], -pt[1]))
    frontier: list[tuple[float, float]] = []
    best_y = -float("inf")
    for x, y in ordered:
        if y > best_y:
            frontier.append((x, y))
            best_y = y
    return frontier


def _marker_svg(shape: str, cx: float, cy: float, r: float, fill: str) -> str:
    if shape == "square":
        s = r * 1.75
        return (
            f'  <rect x="{cx - s / 2:.1f}" y="{cy - s / 2:.1f}" width="{s:.1f}" height="{s:.1f}" '
            f'rx="2" fill="{fill}" stroke="{_BG}" stroke-width="1.5"/>'
        )
    if shape == "triangle":
        h = r * 1.9
        w = r * 2.1
        pts = f"{cx:.1f},{cy - h * 0.58:.1f} {cx - w / 2:.1f},{cy + h * 0.45:.1f} {cx + w / 2:.1f},{cy + h * 0.45:.1f}"
        return f'  <polygon points="{pts}" fill="{fill}" stroke="{_BG}" stroke-width="1.5"/>'
    return f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" stroke="{_BG}" stroke-width="1.5"/>'


def _mode_shape(mode: str | None) -> str:
    if mode == "json":
        return "square"
    if mode == "image":
        return "triangle"
    return "circle"


def render_score_by_mode_svg(
    summaries: list[RunSummary],
    aggregates: list[AgentBenchmarkAggregate],
    *,
    game: str = "2048",
) -> str:
    model_aggs, baselines = _split_model_and_baseline_aggregates(aggregates)
    by_row: dict[tuple[str, str | None], dict[str, AgentBenchmarkAggregate]] = defaultdict(dict)
    efforts_per_agent: dict[str, set[str | None]] = defaultdict(set)
    for a in model_aggs:
        mode = a.observation_mode or "text"
        row_key = (a.agent, a.reasoning_effort)
        by_row[row_key][mode] = a
        efforts_per_agent[a.agent].add(a.reasoning_effort)

    # Per-seed scores for overlay dots
    seed_scores: dict[tuple[str, str | None, str], list[int]] = defaultdict(list)
    for s in summaries:
        if s.status != "ok":
            continue
        mode = s.agent_config.get("observation_mode")
        eff = s.agent_config.get("reasoning_effort")
        eff_key = str(eff) if isinstance(eff, str) and eff else None
        if isinstance(mode, str) and mode:
            seed_scores[(s.agent, eff_key, mode)].append(s.final_score)

    # Order rows by best Avg Score across modes (desc)
    row_order = sorted(
        by_row.keys(),
        key=lambda rk: max((m.avg_score for m in by_row[rk].values() if m.runs > 0), default=-1.0),
        reverse=True,
    )
    if not row_order:
        # Baseline-only fallback
        row_order = [(a.agent, a.reasoning_effort) for a in aggregates]
        for a in aggregates:
            by_row[(a.agent, a.reasoning_effort)]["text"] = a

    def _row_label(rk: tuple[str, str | None]) -> str:
        agent, effort = rk
        base = _short_agent_name(agent)
        if effort and (effort != "default" or len(efforts_per_agent.get(agent, set())) > 1):
            return f"{base} ({effort})"
        return base

    row_labels = {rk: _row_label(rk) for rk in row_order}

    present_modes = [
        m for m in _MODE_ORDER if any(m in by_row[rk] for rk in row_order)
    ] or ["text"]

    # Determine linear x-axis max (keep expectimax out of linear scale if models exist so bars stay readable)
    data_max = 0.0
    for rk in row_order:
        for m, agg in by_row[rk].items():
            if agg.runs > 0:
                data_max = max(data_max, agg.avg_score, float(agg.best_score))
            for sc in seed_scores.get((rk[0], rk[1], m), []):
                data_max = max(data_max, float(sc))

    ref_baselines: list[tuple[str, float, str]] = []
    ceiling_parts: list[str] = []
    # Optimal/grid-clearing solvers excluded from the linear axis (and omitted on Snake where BFS clears the grid)
    omit_baselines = {"bfs-snake"}
    if model_aggs:
        if "random" in baselines:
            ref_baselines.append(("Random", baselines["random"].avg_score, "#94A3B8"))
            data_max = max(data_max, baselines["random"].avg_score)
        for b_name, b_agg in sorted(baselines.items()):
            if b_name == "random" or b_name in omit_baselines:
                continue
            pretty = (
                b_name.replace("-2048", "")
                .replace("-snake", "")
                .replace("-minesweeper", "")
                .replace("-match3", "")
                .replace("-", " ")
                .title()
            )
            if data_max > 0 and b_agg.avg_score > data_max * 2.5:
                tile_part = f", tile {b_agg.best_max_tile}" if b_agg.best_max_tile else ""
                ceiling_parts.append(
                    f"{pretty} ceiling: {b_agg.avg_score:,.0f} avg (best {b_agg.best_score:,}{tile_part})"
                )
            else:
                ref_baselines.append((pretty, b_agg.avg_score, "#4ADE80"))
                data_max = max(data_max, b_agg.avg_score)
    ceiling_note = "  •  ".join(ceiling_parts)

    x_max = _nice_max(data_max * 1.08)
    bar_h = 18
    bar_gap = 4
    group_pad = 18
    group_h = len(present_modes) * bar_h + max(0, len(present_modes) - 1) * bar_gap + group_pad

    max_lbl_len = max((len(lbl) for lbl in row_labels.values()), default=0)
    left = max(205, min(300, max_lbl_len * 7 + 26))
    right = 292
    top = 86
    bottom = 52
    width = max(1120, left + 623 + right)
    plot_w = width - left - right
    plot_h = max(88, len(row_order) * group_h + 10)
    height = top + plot_h + bottom

    def sx(v: float) -> float:
        return left + (max(0.0, min(v, x_max)) / x_max) * plot_w

    avg_col_x = left + plot_w + 56
    best_col_x = left + plot_w + 116
    lat_col_x = left + plot_w + 188
    cost_col_x = left + plot_w + 274

    body: list[str] = [
        f'  <text x="24" y="34" fill="{_TEXT}" font-family="{_FONT}" font-size="18" font-weight="700">'
        f'{_esc(game.upper())} — Score, Latency &amp; Cost by Model &amp; Mode</text>',
        f'  <text x="24" y="54" fill="{_MUTED}" font-family="{_FONT}" font-size="12">'
        f'Bars show mean score across seeds; white dots show individual seed scores. '
        f'{_esc(ceiling_note)}</text>',
        f'  <text x="{avg_col_x}" y="{top - 8}" text-anchor="end" fill="{_MUTED}" '
        f'font-family="{_FONT}" font-size="10.5" font-weight="700">AVG</text>',
        f'  <text x="{best_col_x}" y="{top - 8}" text-anchor="end" fill="{_MUTED}" '
        f'font-family="{_FONT}" font-size="10.5" font-weight="700">BEST</text>',
        f'  <text x="{lat_col_x}" y="{top - 8}" text-anchor="end" fill="{_MUTED}" '
        f'font-family="{_FONT}" font-size="10.5" font-weight="700">LATENCY</text>',
        f'  <text x="{cost_col_x}" y="{top - 8}" text-anchor="end" fill="{_MUTED}" '
        f'font-family="{_FONT}" font-size="10.5" font-weight="700">$/100T</text>',
    ]

    # Mode legend (top right)
    lx = width - 24
    for mode in reversed(present_modes):
        label = mode.upper()
        lx -= 72
        body.append(
            f'  <rect x="{lx}" y="22" width="11" height="11" rx="2.5" fill="{_MODE_COLORS[mode]}"/>'
        )
        body.append(
            f'  <text x="{lx + 16}" y="32" fill="{_TEXT}" font-family="{_FONT}" font-size="11.5" '
            f'font-weight="600">{_esc(label)}</text>'
        )

    # Plot panel background
    body.append(
        f'  <rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" rx="6" '
        f'fill="{_PANEL}" stroke="{_BORDER}" stroke-width="1"/>'
    )

    # Vertical grid lines & x ticks
    n_ticks = 5
    for i in range(n_ticks + 1):
        val = (x_max / n_ticks) * i
        x = sx(val)
        body.append(
            f'  <line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + plot_h}" '
            f'stroke="{_GRID}" stroke-width="1"/>'
        )
        body.append(
            f'  <text x="{x:.1f}" y="{top + plot_h + 20}" text-anchor="middle" '
            f'fill="{_MUTED}" font-family="{_FONT}" font-size="11">{_esc(_fmt_score(val))}</text>'
        )
    body.append(
        f'  <text x="{left + plot_w / 2:.1f}" y="{height - 12}" text-anchor="middle" '
        f'fill="{_MUTED}" font-family="{_FONT}" font-size="11.5" font-weight="600">Score</text>'
    )

    # Baseline reference lines
    for name, bval, color in ref_baselines:
        bx = sx(bval)
        body.append(
            f'  <line x1="{bx:.1f}" y1="{top}" x2="{bx:.1f}" y2="{top + plot_h}" '
            f'stroke="{color}" stroke-width="1.5" stroke-dasharray="5,4" opacity="0.85"/>'
        )
        body.append(
            f'  <text x="{bx:.1f}" y="{top - 8}" text-anchor="middle" fill="{color}" '
            f'font-family="{_FONT}" font-size="10.5" font-weight="600">'
            f'{_esc(name)} ({bval:,.0f})</text>'
        )

    # Grouped bars + per-seed dots
    y_cursor = top + 10
    for rk in row_order:
        modes_map = by_row[rk]
        center_y = y_cursor + (len(present_modes) * bar_h + (len(present_modes) - 1) * bar_gap) / 2
        body.append(
            f'  <text x="{left - 12}" y="{center_y + 4:.1f}" text-anchor="end" fill="{_TEXT}" '
            f'font-family="{_FONT}" font-size="12" font-weight="600">{_esc(row_labels[rk])}</text>'
        )
        for m_idx, mode in enumerate(present_modes):
            by = y_cursor + m_idx * (bar_h + bar_gap)
            agg = modes_map.get(mode)
            color = _MODE_COLORS.get(mode, "#38BDF8")
            if agg is None:
                continue
            if agg.runs == 0:
                pill_text = "N/A (unsupported)" if agg.status == "unsupported" else "ERROR"
                pill_col = "#64748B" if agg.status == "unsupported" else "#EF4444"
                body.append(
                    f'  <rect x="{left + 6}" y="{by + 2}" width="112" height="{bar_h - 4}" rx="4" '
                    f'fill="{_BG}" stroke="{pill_col}" stroke-width="1" stroke-dasharray="3,2"/>'
                )
                body.append(
                    f'  <text x="{left + 62}" y="{by + bar_h - 5}" text-anchor="middle" '
                    f'fill="{pill_col}" font-family="{_FONT}" font-size="10" font-weight="600">'
                    f'{_esc(pill_text)}</text>'
                )
                continue

            bw = max(2.0, sx(agg.avg_score) - left)
            body.append(
                f'  <rect x="{left}" y="{by}" width="{bw:.1f}" height="{bar_h}" rx="3.5" '
                f'fill="{color}" opacity="0.88"/>'
            )
            # Per-seed dots
            for sc in seed_scores.get((rk[0], rk[1], mode), []):
                dx = sx(float(sc))
                dy = by + bar_h / 2
                body.append(
                    f'  <circle cx="{dx:.1f}" cy="{dy:.1f}" r="3" fill="#FFFFFF" '
                    f'stroke="{_BG}" stroke-width="1" opacity="0.9"/>'
                )
            # Clean aligned right-hand AVG, BEST, LATENCY, and $/100T columns
            cost_lbl = (
                "free"
                if agg.cost_per_100_turns_usd <= 0.0
                else _fmt_usd_short(agg.cost_per_100_turns_usd)
            )
            body.append(
                f'  <text x="{avg_col_x}" y="{by + bar_h - 5}" text-anchor="end" fill="{_TEXT}" '
                f'font-family="{_FONT}" font-size="11" font-weight="700">'
                f'{agg.avg_score:,.0f}</text>'
            )
            body.append(
                f'  <text x="{best_col_x}" y="{by + bar_h - 5}" text-anchor="end" fill="{_MUTED}" '
                f'font-family="{_FONT}" font-size="10.5">'
                f'{agg.best_score:,}</text>'
            )
            body.append(
                f'  <text x="{lat_col_x}" y="{by + bar_h - 5}" text-anchor="end" fill="#CBD5E1" '
                f'font-family="{_FONT}" font-size="10.5">'
                f'{agg.avg_latency_ms:,.0f} ms</text>'
            )
            body.append(
                f'  <text x="{cost_col_x}" y="{by + bar_h - 5}" text-anchor="end" fill="{_MUTED}" '
                f'font-family="{_FONT}" font-size="10.5">'
                f'{_esc(cost_lbl)}</text>'
            )
        y_cursor += group_h

    return _svg_wrap(width, height, body)


def _render_pareto_scatter_svg(
    aggregates: list[AgentBenchmarkAggregate],
    *,
    kind: str,  # "cost" | "latency"
    game: str = "2048",
) -> str:
    model_aggs, baselines = _split_model_and_baseline_aggregates(aggregates)
    valid = [a for a in model_aggs if a.runs > 0]

    width = 960
    height = 520
    left = 86
    right = 230
    top = 74
    bottom = 62
    plot_w = width - left - right
    plot_h = height - top - bottom

    if kind == "cost":
        title = f"{game.upper()} — Score vs. Cost Pareto Frontier"
        subtitle = "X-axis: Cost per 100 turns (symlog scale, top-left = best value). Shape = observation mode."
        x_label = "Cost per 100 Turns (USD, symlog)"
    else:
        title = f"{game.upper()} — Score vs. Latency Pareto Frontier"
        subtitle = "X-axis: Avg ms/turn with thin whisker extending to P95 ms (top-left = fastest & strongest)."
        x_label = "Latency per Turn (ms)"

    body: list[str] = [
        f'  <text x="24" y="34" fill="{_TEXT}" font-family="{_FONT}" font-size="18" font-weight="700">'
        f'{_esc(title)}</text>',
        f'  <text x="24" y="54" fill="{_MUTED}" font-family="{_FONT}" font-size="12">'
        f'{_esc(subtitle)}</text>',
        f'  <rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" rx="6" '
        f'fill="{_PANEL}" stroke="{_BORDER}" stroke-width="1"/>',
    ]

    if not valid:
        body.append(
            f'  <text x="{left + plot_w / 2:.1f}" y="{top + plot_h / 2:.1f}" text-anchor="middle" '
            f'fill="{_MUTED}" font-family="{_FONT}" font-size="13">'
            f'No decision/LLM model runs yet — run a model to populate this Pareto chart.</text>'
        )
        return _svg_wrap(width, height, body)

    # Stable color assignment per agent
    unique_agents = list(dict.fromkeys(a.agent for a in valid))
    agent_colors = {
        ag: _MODEL_PALETTE[idx % len(_MODEL_PALETTE)] for idx, ag in enumerate(unique_agents)
    }

    # Y-axis range
    y_data_max = max(a.avg_score for a in valid)
    ref_lines: list[tuple[str, float, str]] = []
    if "random" in baselines:
        ref_lines.append(("Random", baselines["random"].avg_score, "#94A3B8"))
        y_data_max = max(y_data_max, baselines["random"].avg_score)
    for b_name, b_agg in sorted(baselines.items()):
        if b_name == "random":
            continue
        if b_agg.avg_score <= y_data_max * 2.5:
            pretty = b_name.replace("-2048", "").replace("-snake", "").replace("-minesweeper", "").replace("-match3", "").replace("-", " ").title()
            ref_lines.append((pretty, b_agg.avg_score, "#4ADE80"))
            y_data_max = max(y_data_max, b_agg.avg_score)
    y_max = _nice_max(y_data_max * 1.08)

    def sy(v: float) -> float:
        return top + plot_h - (max(0.0, min(v, y_max)) / y_max) * plot_h

    # X-axis transform
    if kind == "cost":
        raw_xs = [a.cost_per_100_turns_usd for a in valid]
        pos_xs = [x for x in raw_xs if x > 0]
        linthresh = min(pos_xs) * 0.5 if pos_xs else 0.0005
        max_x = max(max(raw_xs, default=0.0), 0.001)
        tick_candidates = [0.0, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]
        x_ticks = [0.0] + [t for t in tick_candidates[1:] if t <= max_x * 1.15]
        if len(x_ticks) == 1:
            x_ticks.append(max_x)
        axis_top_x = max(max_x * 1.15, max(x_ticks))
        max_t = math.asinh(axis_top_x / max(linthresh, 1e-9)) or 1.0

        def sx(v: float) -> float:
            t = math.asinh(max(0.0, v) / max(linthresh, 1e-9))
            return left + 18 + (t / max_t) * (plot_w - 36)
    else:
        max_x = _nice_max(max(max(a.avg_latency_ms, a.p95_latency_ms) for a in valid) * 1.1)

        def sx(v: float) -> float:
            return left + 12 + (max(0.0, min(v, max_x)) / max_x) * (plot_w - 24)

        x_ticks = [(max_x / 5) * i for i in range(6)]

    # Horizontal grid + Y ticks
    for i in range(6):
        yv = (y_max / 5) * i
        y = sy(yv)
        body.append(
            f'  <line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" '
            f'stroke="{_GRID}" stroke-width="1"/>'
        )
        body.append(
            f'  <text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" fill="{_MUTED}" '
            f'font-family="{_FONT}" font-size="11">{_esc(_fmt_score(yv))}</text>'
        )

    # Vertical grid + X ticks
    for xv in x_ticks:
        x = sx(xv)
        body.append(
            f'  <line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + plot_h}" '
            f'stroke="{_GRID}" stroke-width="1"/>'
        )
        tick_lbl = _fmt_usd_short(xv) if kind == "cost" else f"{xv:.0f}"
        body.append(
            f'  <text x="{x:.1f}" y="{top + plot_h + 20}" text-anchor="middle" fill="{_MUTED}" '
            f'font-family="{_FONT}" font-size="11">{_esc(tick_lbl)}</text>'
        )

    body.append(
        f'  <text x="{left + plot_w / 2:.1f}" y="{height - 14}" text-anchor="middle" '
        f'fill="{_MUTED}" font-family="{_FONT}" font-size="11.5" font-weight="600">'
        f'{_esc(x_label)}</text>'
    )
    body.append(
        f'  <text x="20" y="{top + plot_h / 2:.1f}" text-anchor="middle" fill="{_MUTED}" '
        f'font-family="{_FONT}" font-size="11.5" font-weight="600" '
        f'transform="rotate(-90 20 {top + plot_h / 2:.1f})">Avg Score</text>'
    )

    # Baseline horizontal lines
    for name, bval, color in ref_lines:
        by = sy(bval)
        body.append(
            f'  <line x1="{left}" y1="{by:.1f}" x2="{left + plot_w}" y2="{by:.1f}" '
            f'stroke="{color}" stroke-width="1.3" stroke-dasharray="5,4" opacity="0.8"/>'
        )
        body.append(
            f'  <text x="{left + plot_w - 6}" y="{by - 5:.1f}" text-anchor="end" fill="{color}" '
            f'font-family="{_FONT}" font-size="10.5" font-weight="600">'
            f'{_esc(name)} ({bval:,.0f})</text>'
        )

    # Pareto frontier line
    pts = [
        (a.cost_per_100_turns_usd if kind == "cost" else a.avg_latency_ms, a.avg_score)
        for a in valid
    ]
    frontier = _compute_pareto_frontier(pts)
    if len(frontier) >= 2:
        poly = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in frontier)
        body.append(
            f'  <polyline points="{poly}" fill="none" stroke="#38BDF8" '
            f'stroke-width="2" stroke-dasharray="6,4" opacity="0.75"/>'
        )

    # P95 whiskers (latency chart only)
    if kind == "latency":
        for a in valid:
            color = agent_colors[a.agent]
            x1 = sx(a.avg_latency_ms)
            x2 = sx(max(a.avg_latency_ms, a.p95_latency_ms))
            y = sy(a.avg_score)
            body.append(
                f'  <line x1="{x1:.1f}" y1="{y:.1f}" x2="{x2:.1f}" y2="{y:.1f}" '
                f'stroke="{color}" stroke-width="2" opacity="0.45"/>'
            )
            body.append(
                f'  <line x1="{x2:.1f}" y1="{y - 4:.1f}" x2="{x2:.1f}" y2="{y + 4:.1f}" '
                f'stroke="{color}" stroke-width="1.5" opacity="0.65"/>'
            )

    # Data points
    for a in valid:
        color = agent_colors[a.agent]
        cx = sx(a.cost_per_100_turns_usd if kind == "cost" else a.avg_latency_ms)
        cy = sy(a.avg_score)
        body.append(_marker_svg(_mode_shape(a.observation_mode), cx, cy, 6.5, color))

    # Right-hand legend (Models + Mode shapes)
    leg_x = left + plot_w + 18
    leg_y = top + 12
    body.append(
        f'  <text x="{leg_x}" y="{leg_y}" fill="{_MUTED}" font-family="{_FONT}" '
        f'font-size="10.5" font-weight="700">MODELS</text>'
    )
    leg_y += 16
    for ag in unique_agents[:12]:
        col = agent_colors[ag]
        body.append(f'  <circle cx="{leg_x + 5}" cy="{leg_y - 4}" r="4.5" fill="{col}"/>')
        body.append(
            f'  <text x="{leg_x + 16}" y="{leg_y}" fill="{_TEXT}" font-family="{_FONT}" '
            f'font-size="11">{_esc(_short_agent_name(ag))}</text>'
        )
        leg_y += 20

    leg_y += 12
    body.append(
        f'  <text x="{leg_x}" y="{leg_y}" fill="{_MUTED}" font-family="{_FONT}" '
        f'font-size="10.5" font-weight="700">OBSERVATION MODE</text>'
    )
    leg_y += 18
    for mode, shape in (("text", "circle"), ("json", "square"), ("image", "triangle")):
        body.append(_marker_svg(shape, leg_x + 5, leg_y - 4, 5.0, "#CBD5E1"))
        body.append(
            f'  <text x="{leg_x + 16}" y="{leg_y}" fill="{_TEXT}" font-family="{_FONT}" '
            f'font-size="11">{mode}</text>'
        )
        leg_y += 20

    if len(frontier) >= 2:
        leg_y += 8
        body.append(
            f'  <line x1="{leg_x}" y1="{leg_y - 4}" x2="{leg_x + 18}" y2="{leg_y - 4}" '
            f'stroke="#38BDF8" stroke-width="2" stroke-dasharray="5,3"/>'
        )
        body.append(
            f'  <text x="{leg_x + 24}" y="{leg_y}" fill="{_MUTED}" font-family="{_FONT}" '
            f'font-size="10.5">Pareto frontier</text>'
        )

    return _svg_wrap(width, height, body)


def _lerp_color(t: float) -> str:
    """Interpolate cleanly from dark slate (#1E293B) -> teal (#0284C7) -> emerald (#10B981)."""
    t = max(0.0, min(1.0, t))
    stops = [
        (0.0, (30, 41, 59)),
        (0.5, (2, 132, 199)),
        (1.0, (16, 185, 129)),
    ]
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t <= t1:
            u = (t - t0) / max(t1 - t0, 1e-9)
            r = int(round(c0[0] + (c1[0] - c0[0]) * u))
            g = int(round(c0[1] + (c1[1] - c0[1]) * u))
            b = int(round(c0[2] + (c1[2] - c0[2]) * u))
            return f"#{r:02X}{g:02X}{b:02X}"
    return "#10B981"


def render_modality_heatmap_svg(
    aggregates: list[AgentBenchmarkAggregate],
    *,
    game: str = "2048",
) -> str:
    model_aggs, _ = _split_model_and_baseline_aggregates(aggregates)
    by_agent: dict[str, dict[str, AgentBenchmarkAggregate]] = defaultdict(dict)
    for a in model_aggs:
        by_agent[a.agent][a.observation_mode or "text"] = a

    agent_order = sorted(
        by_agent.keys(),
        key=lambda ag: max((m.avg_score for m in by_agent[ag].values() if m.runs > 0), default=-1.0),
        reverse=True,
    )

    left = 225
    right = 32
    top = 92
    bottom = 34
    col_w = 195
    row_h = 46
    width = left + len(_MODE_ORDER) * col_w + right
    height = top + max(1, len(agent_order)) * row_h + bottom

    body: list[str] = [
        f'  <text x="24" y="34" fill="{_TEXT}" font-family="{_FONT}" font-size="17" font-weight="700">'
        f'{_esc(game.upper())} — Modality Heatmap (Avg Score &amp; Δ vs Text)</text>',
        f'  <text x="24" y="54" fill="{_MUTED}" font-family="{_FONT}" font-size="12">'
        f'Rows sorted by best score. Grey N/A cells indicate unsupported image inputs.</text>',
    ]

    if not agent_order:
        body.append(
            f'  <text x="{width / 2:.1f}" y="{top + 24}" text-anchor="middle" '
            f'fill="{_MUTED}" font-family="{_FONT}" font-size="13">'
            f'No decision/LLM model runs yet.</text>'
        )
        return _svg_wrap(width, height, body)

    scores = [a.avg_score for a in model_aggs if a.runs > 0]
    min_sc = min(scores) if scores else 0.0
    max_sc = max(scores) if scores else 1.0
    span = max(max_sc - min_sc, 1.0)

    # Column headers
    for c_idx, mode in enumerate(_MODE_ORDER):
        cx = left + c_idx * col_w + col_w / 2
        body.append(
            f'  <text x="{cx:.1f}" y="{top - 12}" text-anchor="middle" fill="{_MODE_COLORS[mode]}" '
            f'font-family="{_FONT}" font-size="12.5" font-weight="700">{mode.upper()}</text>'
        )

    # Cells
    for r_idx, ag in enumerate(agent_order):
        ry = top + r_idx * row_h
        body.append(
            f'  <text x="{left - 14}" y="{ry + row_h / 2 + 4:.1f}" text-anchor="end" '
            f'fill="{_TEXT}" font-family="{_FONT}" font-size="12" font-weight="600">'
            f'{_esc(_short_agent_name(ag))}</text>'
        )
        text_agg = by_agent[ag].get("text")
        text_base = text_agg.avg_score if (text_agg and text_agg.runs > 0 and text_agg.avg_score > 0) else None

        for c_idx, mode in enumerate(_MODE_ORDER):
            cx = left + c_idx * col_w + 4
            cw = col_w - 8
            ch = row_h - 6
            cy = ry + 3
            agg = by_agent[ag].get(mode)
            if agg is None:
                body.append(
                    f'  <rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" rx="6" '
                    f'fill="{_PANEL}" stroke="{_BORDER}" stroke-width="1"/>'
                )
                body.append(
                    f'  <text x="{cx + cw / 2:.1f}" y="{cy + ch / 2 + 4:.1f}" text-anchor="middle" '
                    f'fill="{_SUBTLE}" font-family="{_FONT}" font-size="11">—</text>'
                )
                continue
            if agg.runs == 0:
                lbl = "N/A (unsupported)" if agg.status == "unsupported" else "ERROR"
                col = "#64748B" if agg.status == "unsupported" else "#EF4444"
                body.append(
                    f'  <rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" rx="6" '
                    f'fill="#162032" stroke="{col}" stroke-width="1" stroke-dasharray="4,3"/>'
                )
                body.append(
                    f'  <text x="{cx + cw / 2:.1f}" y="{cy + ch / 2 + 4:.1f}" text-anchor="middle" '
                    f'fill="{col}" font-family="{_FONT}" font-size="10.5" font-weight="600">{lbl}</text>'
                )
                continue

            norm = (agg.avg_score - min_sc) / span if len(scores) > 1 else 0.65
            fill = _lerp_color(norm)
            body.append(
                f'  <rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" rx="6" '
                f'fill="{fill}" stroke="{_BG}" stroke-width="1"/>'
            )
            delta_str = ""
            if mode != "text" and text_base is not None:
                pct = ((agg.avg_score - text_base) / text_base) * 100.0
                sign = "+" if pct >= 0 else ""
                delta_str = f" ({sign}{pct:.0f}%)"
            body.append(
                f'  <text x="{cx + cw / 2:.1f}" y="{cy + ch / 2 - 1:.1f}" text-anchor="middle" '
                f'fill="{_TEXT}" font-family="{_FONT}" font-size="12.5" font-weight="700">'
                f'{agg.avg_score:,.0f}{_esc(delta_str)}</text>'
            )
            body.append(
                f'  <text x="{cx + cw / 2:.1f}" y="{cy + ch / 2 + 13:.1f}" text-anchor="middle" '
                f'fill="#E2E8F0" font-family="{_FONT}" font-size="10" opacity="0.88">'
                f'{agg.avg_latency_ms:.0f} ms  •  {_esc(_fmt_usd_short(agg.cost_per_100_turns_usd))}/100t</text>'
            )

    return _svg_wrap(width, height, body)


def generate_benchmark_charts(
    summaries: list[RunSummary],
    output_dir: str | Path,
    *,
    game: str | None = None,
) -> list[Path]:
    """Write the primary score chart (SVG + PNG) into `<output_dir>/charts/`."""
    out_dir = Path(output_dir) / "charts"
    out_dir.mkdir(parents=True, exist_ok=True)
    aggregates = aggregate_summaries(summaries)
    resolved_game = game or (summaries[0].game if summaries else "benchmark")

    specs: list[tuple[str, str]] = [
        ("score_by_mode", render_score_by_mode_svg(summaries, aggregates, game=resolved_game)),
    ]

    primary_paths: list[Path] = []
    for stem, svg_text in specs:
        svg_path = out_dir / f"{stem}.svg"
        svg_path.write_text(svg_text, encoding="utf-8")
        png_path = out_dir / f"{stem}.png"
        if _render_svg_to_png(svg_text, png_path, scale=2.0):
            primary_paths.append(png_path)
        else:
            primary_paths.append(svg_path)
    return primary_paths
