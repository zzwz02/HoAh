"""Shared visual styles and scalable line icons for the desktop UI."""

from pathlib import Path

from PySide6.QtGui import QIcon, QPixmap

TEXT = "#192d40"
MUTED = "#61748a"
TEAL = "#087e78"

# Paths share a 24-unit grid. Rasterize at multiple sizes for Windows display scaling.
_PATHS = {
    "wave": "M3 10v4 M7.5 6v12 M12 2v20 M16.5 7v10 M21 10v4",
    "people": "M14 8a4 4 0 1 1-8 0 4 4 0 0 1 8 0 M2 21v-1a6 5 0 0 1 6-5h4a6 5 0 0 1 6 5v1 M17 5a3 3 0 0 1 0 6 M19 15q3 1 3 5",
    "photo": "M5 3h14q2 0 2 2v14q0 2-2 2H5q-2 0-2-2V5q0-2 2-2 M3 18l5-5 4 4 5-6 4 4 M10 8a1.5 1.5 0 1 1-3 0 1.5 1.5 0 0 1 3 0",
    "settings": "M3 6h5m5 0h8M3 12h10m5 0h3M3 18h3m5 0h10 M13 6a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0 M18 12a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0 M11 18a2.5 2.5 0 1 1-5 0 2.5 2.5 0 0 1 5 0",
    "folder": "M4 5h6l2 2h8q2 0 2 2v9q0 2-2 2H4q-2 0-2-2V7q0-2 2-2 M2 10h20",
    "copy": "M10 8h9q2 0 2 2v9q0 2-2 2h-9q-2 0-2-2v-9q0-2 2-2 M5 16q-2 0-2-2V5q0-2 2-2h9q2 0 2 2",
    "refresh": "M3 5v6h6 M3 11a9 9 0 1 1 2 7",
    "import": "M12 3v12m-5-5 5 5 5-5 M3 15v4q0 2 2 2h14q2 0 2-2v-4",
    "spark": "M10 3q0 9 8 9-8 0-8 9 0-9-8-9 8 0 8-9 M19 2v6m-3-3h6",
    "edit": "M4 16L17 3l4 4L8 20l-5 1z M14 6l4 4 M14 20h7",
    "check": "M4 12l5 5L20 6",
    "play": "M6 4l13 8-13 8Z",
    "pause": "M6 4h4v16H6zM14 4h4v16h-4z",
}


def icon(name: str, color: str = "#425a70") -> QIcon:
    fill = color if name in ("play", "pause") else "none"
    result = QIcon()
    for size in (16, 24, 32, 48, 64):
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24">'
               f'<path d="{_PATHS[name]}" stroke="{color}" stroke-width="1.8" stroke-linecap="round" '
               f'stroke-linejoin="round" fill="{fill}"/></svg>')
        pix = QPixmap()
        pix.loadFromData(svg.encode(), "SVG")
        result.addPixmap(pix)
    return result


MENU_QSS = """
QMenu { background: white; color: #192d40; border: 1px solid #dbe4eb; border-radius: 8px;
    padding: 5px; font-family: "Microsoft YaHei UI"; font-size: 9.5pt; }
QMenu::item { padding: 7px 20px 7px 26px; border-radius: 5px; }
QMenu::item:selected { background: #def5f1; color: #086962; }
QMenu::item:disabled { color: #97a6b6; }
QMenu::separator { height: 1px; background: #e6ebed; margin: 4px 8px; }
QMenu::indicator { width: 14px; height: 14px; left: 6px; }
"""

_CHEVRON = Path(__file__).with_name("chevron.svg").as_posix()

MAIN_QSS = """
QWidget { color: #192d40; font-family: "Microsoft YaHei UI"; font-size: 10pt; }
QMainWindow, QWidget#workspace, QDialog { background: #f2f5f9; }
QDialog#redoDialog { background: white; }
QLabel#redoHeading { font-size: 13pt; font-weight: bold; }
QLabel#redoBadge { background: #fff0ee; border-radius: 18px; }
QFrame#redoDetails { background: #f3f6f9; border-radius: 9px; }
QLabel#redoLost { color: #b83d39; font-weight: bold; }
QLabel#redoKept { color: #08736c; font-weight: bold; }
QDialog#redoDialog QPushButton { padding: 7px 16px; }
QDialog#redoDialog QPushButton#redoConfirm { color: white; background: #bd3f3b; border-color: #bd3f3b; }
QDialog#redoDialog QPushButton#redoConfirm:hover { background: #a63230; }
QDialog#redoDialog QPushButton#redoConfirm:pressed { background: #8c2926; }
QDialog#redoDialog QPushButton#redoConfirm:focus { border-color: #6b1717; }
QFrame#panel, QGroupBox, QTabWidget::pane {
    background: white; border: 1px solid #dfe6ee; border-radius: 12px; }
QGroupBox { margin-top: 15px; padding: 12px 6px 6px; }
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 5px; font-weight: bold; }
QLabel, QCheckBox { background: transparent; }
QLabel#muted { color: #61748a; font-size: 9.5pt; }
QLabel#title { font-weight: bold; font-size: 11pt; }
QLabel#brand { font: bold 15pt "Segoe UI"; color: #132b40; }
QLabel#logo { background: #087e78; border-radius: 10px; }
QLabel#count { font: bold 9pt "Segoe UI"; color: #486279; background: #edf2f7; padding: 2px 7px; border-radius: 9px; }
QLabel#errorBanner { background: #fff1ef; color: #a22b27; border: 1px solid #ffd3cf; border-radius: 7px; padding: 7px 9px; }
QFrame#recorder { background: qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #12283f,stop:1 #13464f); border-radius: 14px; }
QLabel#timer { font: bold 22pt "Consolas"; color: white; }
QFrame#recorder QLabel#caption { color: #bad5df; font-size: 9pt; }
QFrame#recorder QComboBox { background: #f7fbfd; border: 1px solid #f7fbfd; padding: 7px 10px; }
QFrame#recorder QComboBox:disabled { color: #687f91; background: #d0dce4; border-color: #d0dce4; }
QFrame#recorder QComboBox:hover, QFrame#recorder QComboBox:focus { border-color: #40dec9; }
QFrame#tabs { background: #edf2f6; border-radius: 9px; }
QFrame#tabs QPushButton { background: transparent; border: 1px solid transparent; color: #52687c; padding: 4px 12px; }
QFrame#tabs QPushButton:checked { background: white; border-color: #dce5ed; color: #08736c; font-weight: bold; }
QFrame#tabs QPushButton:hover { color: #08736c; }
QPushButton { background: white; border: 1px solid #d6e0e9; border-radius: 7px; padding: 6px 11px; }
QPushButton:hover { background: #f1f9f8; border-color: #97cfca; color: #08736c; }
QPushButton:focus, QFrame#tabs QPushButton:focus { border-color: #159c95; }
QPushButton:pressed { background: #dbf2ef; }
QPushButton:disabled { color: #93a4b6; background: #f4f7fa; border-color: #e4ebf0; }
QPushButton#primary { background: #087e78; color: white; border-color: #087e78; }
QPushButton#primary:hover { background: #066b66; }
QPushButton#primary:pressed { background: #075a55; }
QPushButton#primary:focus { border-color: #54d1c6; }
QPushButton#primary:disabled { background: #9abeba; border-color: #9abeba; color: white; }
QPushButton#quiet { background: transparent; border-color: transparent; color: #3e576d; padding: 6px 8px; }
QPushButton#quiet:disabled { color: #93a4b6; }
QPushButton#quiet:hover, QPushButton#quiet:focus { background: #e1eaf1; border-color: #d7e2eb; }
QPushButton#secondary { color: #076d66; border-color: #c4e6e1; background: #eaf8f6; }
QPushButton#secondary:hover { background: #d6f2ee; }
QPushButton#secondary:disabled { color: #789792; background: #f1f6f6; border-color: #e0ecea; }
QPushButton#danger { color: #b53e3c; }
QPushButton#danger:hover { background: #fff2f1; border-color: #edb2ae; }
QLineEdit, QPlainTextEdit, QTextEdit, QListWidget, QComboBox {
    background: white; border: 1px solid #d4dfe8; border-radius: 7px; padding: 5px 7px;
    selection-background-color: #b9ece5; selection-color: #142c3e; }
QComboBox::drop-down { subcontrol-origin: padding; width: 24px; border: 0; }
QComboBox::down-arrow { image: url("@chevron"); width: 14px; height: 14px; }
QComboBox QAbstractItemView { background: white; border: 1px solid #d9e4ea; padding: 4px; outline: none;
    selection-background-color: #def5f1; selection-color: #086962; }
QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus { border-color: #199990; }
QLineEdit:disabled, QComboBox:disabled { color: #8798a9; background: #f4f7fa; }
QListWidget { outline: none; padding: 4px; }
QListWidget::item { padding: 9px 6px; border-radius: 6px; }
QListWidget::item:selected { background: #dcf4f0; color: #076a65; }
QListWidget::item:hover:!selected { background: #f1f5f9; }
QListWidget#sessions, QPlainTextEdit#transcript { border: none; padding: 0; }
QPlainTextEdit#transcript { font-size: 11pt; }
QFrame#review { background: #f1f7f9; border-radius: 8px; }
QFrame#review QPushButton#quiet { color: #086d66; font-weight: bold; }
QFrame#review QPushButton#quiet:hover { background: #dbf0ef; }
QFrame#rule { background: #e8edf2; border: none; }
QProgressBar { background: #e9eff4; border: 0; border-radius: 3px; max-height: 6px; }
QProgressBar::chunk { background: #129f94; border-radius: 3px; }
QSplitter::handle { background: transparent; }
QTabBar::tab { background: transparent; padding: 8px 18px; color: #607387; border-bottom: 3px solid transparent; }
QTabBar::tab:selected { color: #08736c; font-weight: bold; border-bottom-color: #087e78; }
QTabWidget::pane { top: -1px; padding: 6px; }
QScrollBar:vertical { width: 9px; margin: 0; background: transparent; }
QScrollBar::handle:vertical { min-height: 30px; border-radius: 4px; background: #cdd8e1; }
QScrollBar::handle:vertical:hover { background: #97adb9; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QToolTip { color: white; background: #1a3245; border: 0; padding: 6px; }
""".replace("@chevron", _CHEVRON) + MENU_QSS
