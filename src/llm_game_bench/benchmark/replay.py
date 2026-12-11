"""Deterministic run replay to animated GIF for any logged benchmark run."""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from llm_game_bench.bootstrap import build_default_registry, build_default_renderer_registry
from llm_game_bench.core.registry import Registry
from llm_game_bench.core.types import GameState, RunSummary, TurnRecord

_HUD_BG = (15, 23, 42)
_HUD_BORDER = (51, 65, 85)
_TEXT_MAIN = (248, 250, 252)
_TEXT_MUTED = (148, 163, 184)
_ACCENT = (56, 189, 248)
_WIN_COL = (74, 222, 128)
_OVER_COL = (251, 113, 133)


def _load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_dirs = [
        Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts",
        Path("/usr/share/fonts/truetype/dejavu"),
        Path("/System/Library/Fonts"),
    ]
    names = (
        ("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf")
        if bold
        else ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf")
    )
    for directory in font_dirs:
        if not directory.is_dir():
            continue
        for name in names:
            path = directory / name
            if path.is_file():
                try:
                    return ImageFont.truetype(str(path), size=size)
                except OSError:
                    continue
    return ImageFont.load_default()


def _compose_frame(
    board_img: Image.Image,
    *,
    title: str,
    turn: int,
    total_turns: int,
    score: int,
    action: str | None,
    status_badge: str | None,
    status_color: tuple[int, int, int],
    font_title: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    font_meta: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> Image.Image:
    hud_h = 56
    w, h = board_img.size
    canvas = Image.new("RGB", (w, h + hud_h), _HUD_BG)
    draw = ImageDraw.Draw(canvas)

    draw.text((12, 8), title, fill=_TEXT_MAIN, font=font_title)
    move_txt = f"Move: {action}" if action else "Start"
    meta_txt = f"Turn {turn}/{total_turns}   Score: {score:,}   {move_txt}"
    draw.text((12, 31), meta_txt, fill=_TEXT_MUTED, font=font_meta)

    if status_badge:
        bbox = draw.textbbox((0, 0), status_badge, font=font_title)
        bw = bbox[2] - bbox[0]
        draw.text((w - bw - 12, 30), status_badge, fill=status_color, font=font_title)

    draw.line([(0, hud_h - 1), (w, hud_h - 1)], fill=_HUD_BORDER, width=1)
    canvas.paste(board_img.convert("RGB"), (0, hud_h))
    return canvas


def _render_state_image(renderer, state: GameState, size: int) -> Image.Image:
    part = renderer(state, size=size)
    assert part.data_base64 is not None
    raw = base64.b64decode(part.data_base64)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def export_run_gif(
    run_path: str | Path,
    *,
    output_path: str | Path | None = None,
    fps: float = 10.0,
    size: int = 384,
    end_pause_ms: int = 1800,
    registry: Registry | None = None,
) -> Path:
    """Replay a logged run (`summary.json` + `events.jsonl`) into an animated GIF."""
    target = Path(run_path)
    run_dir = target.parent if target.is_file() else target
    summary_file = run_dir / "summary.json"
    events_file = run_dir / "events.jsonl"
    if not summary_file.is_file() or not events_file.is_file():
        raise FileNotFoundError(
            f"Expected both summary.json and events.jsonl in {run_dir}"
        )

    summary = RunSummary.model_validate(json.loads(summary_file.read_text(encoding="utf-8")))
    turns = [
        TurnRecord.model_validate(json.loads(line))
        for line in events_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    reg = registry or build_default_registry()
    renderers = build_default_renderer_registry()
    renderer = renderers.get(summary.game)
    if renderer is None:
        raise ValueError(f"No board image renderer registered for game '{summary.game}'.")

    game = reg.create_game(summary.game)
    game.reset(seed=summary.seed)

    cfg = summary.agent_config or {}
    mode = cfg.get("observation_mode")
    effort = cfg.get("reasoning_effort")
    tag_parts = [p for p in (mode, effort) if isinstance(p, str) and p and p != "default"]
    tag_str = f" ({'/'.join(tag_parts)})" if tag_parts else ""
    short_agent = summary.agent.removesuffix("-openrouter")
    title = f"{summary.game.upper()} · {short_agent}{tag_str} · seed {summary.seed}"

    font_title = _load_font(13, bold=True)
    font_meta = _load_font(12, bold=False)
    total_turns = len(turns)
    frame_ms = max(20, int(round(1000.0 / max(0.5, fps))))

    frames: list[Image.Image] = []
    durations: list[int] = []

    def _push(state: GameState, turn_num: int, action: str | None, *, is_last: bool) -> None:
        badge: str | None = None
        badge_col = _ACCENT
        if is_last:
            if state.won:
                badge, badge_col = "WON", _WIN_COL
            elif state.is_over:
                badge, badge_col = "GAME OVER", _OVER_COL
        board_img = _render_state_image(renderer, state, size=size)
        frame = _compose_frame(
            board_img,
            title=title,
            turn=turn_num,
            total_turns=total_turns,
            score=state.score,
            action=action,
            status_badge=badge,
            status_color=badge_col,
            font_title=font_title,
            font_meta=font_meta,
        )
        frames.append(frame.quantize(colors=128, method=Image.Quantize.FASTOCTREE))
        durations.append(end_pause_ms if is_last else frame_ms)

    _push(game.get_state(), 0, None, is_last=(total_turns == 0))
    for idx, rec in enumerate(turns, start=1):
        if rec.action is not None and not rec.forfeit and not game.is_over():
            game.step(rec.action)
        _push(game.get_state(), idx, rec.action, is_last=(idx == total_turns))

    out = Path(output_path) if output_path is not None else run_dir / "replay.gif"
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    return out
