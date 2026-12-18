"""PySide6 application bootstrap and dark theme styling."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from llm_game_bench.core.registry import Registry
from llm_game_bench.gui.main_window import WorkbenchWindow
from llm_game_bench.gui.widgets import BoardWidgetRegistry

DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #0F172A;
    color: #E2E8F0;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 13px;
}
#GameTitle {
    font-size: 20px;
    font-weight: 700;
    color: #F8FAFC;
}
#StatusBadge {
    background-color: #1E293B;
    border: 1px solid #475569;
    border-radius: 12px;
    padding: 4px 12px;
    font-weight: 700;
    color: #CBD5E1;
}
#StatusBadge[statusKind="active"] {
    background-color: #0C4A6E;
    border: 1px solid #38BDF8;
    color: #E0F2FE;
}
#StatusBadge[statusKind="thinking"] {
    background-color: #422006;
    border: 1px solid #F59E0B;
    color: #FDE68A;
}
#StatusBadge[statusKind="won"] {
    background-color: #14532D;
    border: 1px solid #4ADE80;
    color: #DCFCE7;
}
#StatusBadge[statusKind="gameover"] {
    background-color: #334155;
    border: 1px solid #F59E0B;
    color: #FEF3C7;
}
#StatusBadge[statusKind="error"] {
    background-color: #7F1D1D;
    border: 1px solid #F87171;
    color: #FEE2E2;
}
#AlertBanner {
    background-color: #450A0A;
    border: 1.5px solid #EF4444;
    border-radius: 10px;
    padding: 8px 12px;
    font-weight: 600;
    color: #FECACA;
}
#MetricCard {
    background-color: #1E293B;
    border: 1px solid #334155;
    border-radius: 10px;
}
#MetricTitle {
    font-size: 10px;
    font-weight: 700;
    color: #94A3B8;
    letter-spacing: 0.6px;
}
#MetricValue {
    font-size: 18px;
    font-weight: 700;
    color: #F8FAFC;
}
#HintLabel, #MutedLabel {
    color: #94A3B8;
    font-size: 11px;
}
QGroupBox {
    border: 1px solid #334155;
    border-radius: 10px;
    margin-top: 8px;
    padding: 8px 8px 6px 8px;
    font-weight: 600;
    color: #CBD5E1;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}
QScrollArea {
    background-color: transparent;
    border: none;
}
QComboBox, QSpinBox, QLineEdit {
    background-color: #1E293B;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 3px 8px;
    color: #F8FAFC;
}
QComboBox QLineEdit {
    border: none;
    padding: 0px;
}
QComboBox QAbstractItemView::item:disabled {
    color: #475569;
}
QPushButton {
    background-color: #1E293B;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 5px 10px;
    font-weight: 600;
    color: #F8FAFC;
}
QPushButton:hover {
    background-color: #334155;
}
QPushButton:disabled {
    color: #64748B;
    background-color: #162032;
}
#PrimaryButton {
    background-color: #2563EB;
    border-color: #3B82F6;
}
#PrimaryButton:hover {
    background-color: #1D4ED8;
}
#AccentButton {
    background-color: #059669;
    border-color: #10B981;
}
#AccentButton:hover {
    background-color: #047857;
}
#LogView {
    background-color: #0B1220;
    border: 1px solid #1E293B;
    border-radius: 6px;
    font-family: "Cascadia Code", "Consolas", monospace;
    font-size: 11px;
    color: #CBD5E1;
}
"""


def launch_gui(
    *,
    game_name: str = "2048",
    agent_name: str = "human",
    seed: int = 42,
    provider: str | None = None,
    model: str | None = None,
    prompt_variant: str = "minimal",
    observation_mode: str = "text",
    image_detail: str = "low",
    image_size: int = 288,
    reasoning_effort: str | None = None,
    runs_dir: str | Path = "runs/gui",
    registry: Registry | None = None,
    ui_registry: BoardWidgetRegistry | None = None,
) -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyleSheet(DARK_STYLESHEET)

    window = WorkbenchWindow(
        initial_game=game_name,
        initial_agent=agent_name,
        initial_seed=seed,
        initial_provider=provider,
        initial_model=model,
        initial_prompt_variant=prompt_variant,
        initial_observation_mode=observation_mode,
        initial_image_detail=image_detail,
        initial_image_size=image_size,
        initial_reasoning_effort=reasoning_effort,
        runs_dir=runs_dir,
        registry=registry,
        ui_registry=ui_registry,
    )
    window.show()
    return app.exec()
