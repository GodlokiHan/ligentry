"""Dark scientific theme for Ligentry (PySide6 Fusion + QSS)."""
from __future__ import annotations

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

# Shared color tokens (also reused by PyVista 3D viewer and Matplotlib plots)
BG_APP = "#0f141e"
BG_PANEL = "#151b26"
BG_ELEVATED = "#1c2433"
BG_INPUT = "#101622"
BORDER = "#2a3548"
BORDER_FOCUS = "#38bdf8"
TEXT_PRIMARY = "#e2e8f0"
TEXT_MUTED = "#94a3b8"
ACCENT = "#38bdf8"
ACCENT_HOVER = "#0ea5e9"
ACCENT_PRESSED = "#0284c7"
DANGER = "#ef4444"
DANGER_HOVER = "#dc2626"
SUCCESS = "#34d399"

DARK_QSS = f"""
QWidget {{
    background-color: {BG_APP};
    color: {TEXT_PRIMARY};
    font-family: "Inter", "Segoe UI", "Noto Sans", sans-serif;
    font-size: 13px;
}}

QMainWindow, QDialog {{
    background-color: {BG_APP};
}}

/* ---- Menu Bar & Menus ---- */
QMenuBar {{
    background-color: {BG_PANEL};
    border-bottom: 1px solid {BORDER};
    padding: 2px 6px;
}}
QMenuBar::item {{
    padding: 5px 10px;
    border-radius: 4px;
    background: transparent;
}}
QMenuBar::item:selected {{
    background-color: {BG_ELEVATED};
    color: {ACCENT};
}}
QMenu {{
    background-color: {BG_PANEL};
    border: 1px solid {BORDER};
    padding: 4px;
}}
QMenu::item {{
    padding: 6px 24px 6px 12px;
    border-radius: 4px;
}}
QMenu::item:selected {{
    background-color: {BG_ELEVATED};
    color: {ACCENT};
}}
QMenu::separator {{
    height: 1px;
    background: {BORDER};
    margin: 4px 8px;
}}

/* ---- Toolbar ---- */
QToolBar {{
    background-color: {BG_PANEL};
    border-bottom: 1px solid {BORDER};
    spacing: 4px;
    padding: 4px 8px;
}}
QToolButton {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 5px 8px;
    color: {TEXT_PRIMARY};
}}
QToolButton:hover {{
    background-color: {BG_ELEVATED};
    border-color: {BORDER};
}}
QToolButton:pressed, QToolButton:checked {{
    background-color: #1e3a5f;
    border-color: {ACCENT};
}}
QToolButton:disabled {{
    color: #475569;
}}

/* ---- Workspace Tabs ---- */
QTabWidget::pane {{
    border: none;
    border-top: 1px solid {BORDER};
    background-color: {BG_APP};
}}
QTabBar::tab {{
    background-color: {BG_PANEL};
    color: {TEXT_MUTED};
    padding: 9px 20px;
    margin-right: 2px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    border: 1px solid {BORDER};
    border-bottom: none;
    font-weight: 600;
}}
QTabBar::tab:hover {{
    color: {TEXT_PRIMARY};
    background-color: {BG_ELEVATED};
}}
QTabBar::tab:selected {{
    background-color: {BG_APP};
    color: {ACCENT};
    border-top: 2px solid {ACCENT};
}}

/* ---- GroupBox Cards ---- */
QGroupBox {{
    background-color: {BG_PANEL};
    border: 1px solid {BORDER};
    border-radius: 8px;
    margin-top: 14px;
    padding: 12px 10px 10px 10px;
    font-weight: 600;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 12px;
    padding: 0 6px;
    color: {ACCENT};
    background-color: {BG_PANEL};
}}

/* ---- Inputs ---- */
QLineEdit, QPlainTextEdit, QTextBrowser, QSpinBox, QDoubleSpinBox, QComboBox {{
    background-color: {BG_INPUT};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 5px 8px;
    color: {TEXT_PRIMARY};
    selection-background-color: {ACCENT_PRESSED};
}}
QLineEdit:focus, QPlainTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border: 1px solid {BORDER_FOCUS};
}}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{
    background-color: #131822;
    color: #475569;
    border-color: #1e293b;
}}
QComboBox::drop-down {{
    border: none;
    width: 22px;
}}
QComboBox QAbstractItemView {{
    background-color: {BG_PANEL};
    border: 1px solid {BORDER};
    selection-background-color: #1e3a5f;
    selection-color: {TEXT_PRIMARY};
}}

/* ---- Buttons ---- */
QPushButton {{
    background-color: {BG_ELEVATED};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 6px 14px;
    font-weight: 600;
    color: {TEXT_PRIMARY};
}}
QPushButton:hover {{
    background-color: #243044;
    border-color: #3b4b66;
}}
QPushButton:pressed {{
    background-color: #1a2333;
}}
QPushButton:disabled,
QPushButton[variant="primary"]:disabled,
QPushButton[variant="danger"]:disabled {{
    background-color: #141a24;
    color: #475569;
    border-color: #1e293b;
}}
QPushButton[variant="primary"] {{
    background-color: {ACCENT_HOVER};
    border: 1px solid {ACCENT};
    color: #0b1120;
}}
QPushButton[variant="primary"]:hover {{
    background-color: {ACCENT};
}}
QPushButton[variant="primary"]:pressed {{
    background-color: {ACCENT_PRESSED};
}}
QPushButton[variant="danger"] {{
    background-color: #7f1d1d;
    border: 1px solid {DANGER};
    color: #fee2e2;
}}
QPushButton[variant="danger"]:hover {{
    background-color: {DANGER_HOVER};
}}

/* ---- Tables ---- */
QTableWidget {{
    background-color: {BG_INPUT};
    alternate-background-color: {BG_PANEL};
    gridline-color: {BORDER};
    border: 1px solid {BORDER};
    border-radius: 6px;
    selection-background-color: #1e3a5f;
    selection-color: #ffffff;
}}
QHeaderView::section {{
    background-color: {BG_ELEVATED};
    color: {TEXT_MUTED};
    padding: 6px 8px;
    border: none;
    border-right: 1px solid {BORDER};
    border-bottom: 1px solid {BORDER};
    font-weight: 600;
}}

/* ---- Progress Bars ---- */
QProgressBar {{
    background-color: {BG_INPUT};
    border: 1px solid {BORDER};
    border-radius: 6px;
    height: 18px;
    text-align: center;
    color: {TEXT_PRIMARY};
    font-weight: 600;
}}
QProgressBar::chunk {{
    background-color: {ACCENT_HOVER};
    border-radius: 5px;
}}

/* ---- Splitters & Scrollbars ---- */
QSplitter::handle {{
    background-color: {BORDER};
}}
QSplitter::handle:horizontal {{
    width: 3px;
}}
QSplitter::handle:vertical {{
    height: 3px;
}}
QScrollArea {{
    border: none;
    background-color: transparent;
}}
QScrollBar:vertical {{
    background: {BG_APP};
    width: 10px;
    margin: 0;
}}
QScrollBar::handle:vertical {{
    background: #2a3548;
    min-height: 24px;
    border-radius: 5px;
}}
QScrollBar::handle:vertical:hover {{
    background: #3b4b66;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}

/* ---- Status Bar & Badges ---- */
QStatusBar {{
    background-color: {BG_PANEL};
    border-top: 1px solid {BORDER};
    color: {TEXT_MUTED};
}}
QLabel[role="badge"] {{
    background-color: {BG_ELEVATED};
    border: 1px solid {BORDER};
    border-radius: 10px;
    padding: 2px 10px;
    color: {ACCENT};
    font-weight: 600;
}}
"""


def apply_theme(app: QApplication) -> None:
    """Apply the dark scientific Fusion palette and stylesheet to `app`."""
    app.setStyle("Fusion")
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, QColor(BG_APP))
    pal.setColor(QPalette.ColorRole.WindowText, QColor(TEXT_PRIMARY))
    pal.setColor(QPalette.ColorRole.Base, QColor(BG_INPUT))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor(BG_PANEL))
    pal.setColor(QPalette.ColorRole.ToolTipBase, QColor(BG_ELEVATED))
    pal.setColor(QPalette.ColorRole.ToolTipText, QColor(TEXT_PRIMARY))
    pal.setColor(QPalette.ColorRole.Text, QColor(TEXT_PRIMARY))
    pal.setColor(QPalette.ColorRole.Button, QColor(BG_ELEVATED))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor(TEXT_PRIMARY))
    pal.setColor(QPalette.ColorRole.BrightText, QColor("#ffffff"))
    pal.setColor(QPalette.ColorRole.Highlight, QColor("#1e3a5f"))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    pal.setColor(QPalette.ColorRole.Link, QColor(ACCENT))
    app.setPalette(pal)
    app.setStyleSheet(DARK_QSS)
