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

_MODE_ORDER: tuple[str, ...] = ("text", "json", "image")
_MODE_COLORS: dict[str, str] = {
    "text": "#38BDF8",   # sky-400
    "json": "#F59E0B",   # amber-500
    "image": "#A78BFA",  # violet-400
}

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
