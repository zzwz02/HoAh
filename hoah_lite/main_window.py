"""Main window and settings dialog."""

from __future__ import annotations

import os
import sqlite3
import threading
from datetime import datetime
from html import escape
from pathlib import Path

from PySide6.QtCore import QEvent, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QFrame, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QInputDialog, QListWidget, QListWidgetItem, QMainWindow, QMenu, QMessageBox, QPlainTextEdit, QProgressBar,
    QPushButton, QSplitter, QStackedWidget, QVBoxLayout, QWidget,
)

from . import astra, config
from .config import SOURCES, result_dir
from .controller import Controller
from .image_dialog import ImageDialog
from .importer import EXTENSIONS, FILE_FILTER
from .playback import PlaybackBar
from .review_bar import ReviewBar
from .speaker_dialog import SegmentDialog, SpeakerDialog
from .recorder import read_meta, read_title, write_title
from . import polisher
from .transcriber import POLISHED_MD, TranscribeError, check_api_key
from .theme import MAIN_QSS, TEAL, icon
from .widgets import LevelMeter, RecordButton, SessionDelegate, TranscriptView, app_icon, clock

TRANSCRIPT_LABELS = {**config.TRACK_LABELS, astra.TIMELINE: "说话人逐字稿"}
STATUS_LABELS = {
    "recording": "录音中",
    "recorded": "待转写",
    "preparing": "合并/切分中",
    "transcribing": "转写中",
    "polishing": "润色中",
    "transcribed": "已转写",
    "error": "失败，可继续",
}
COPY_HINT = "复制当前显示的全部文字。只复制一部分时，选中文字后按 Ctrl+C。"
VIEWS = {"raw": "原始转写", "polished": "润色稿"}


def _label(text, name):
    label = QLabel(text)
    label.setObjectName(name)
    return label


def _button(name, text, role="quiet", color="#425a70"):
    button = QPushButton(icon(name, color), text)
    button.setObjectName(role)
    button.setCursor(Qt.PointingHandCursor)
    button.setIconSize(QSize(17, 17))
    return button


def _rule():
    line = QFrame()
    line.setObjectName("rule")
    line.setFixedHeight(1)
    return line


class RedoDialog(QDialog):
    """Confirm the scope of a restart without changing the selected session."""

    def __init__(self, parent, title, stamp, duration, model, *, imported=False):
        super().__init__(parent)
        self.setObjectName("redoDialog")
        self.setWindowTitle("全部重新转写")
        self.setMinimumWidth(424)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 21, 24, 20)
        layout.setSpacing(17)

        heading = QHBoxLayout()
        heading.setSpacing(11)
        badge = _label("", "redoBadge")
        badge.setFixedSize(36, 36)
        badge.setAlignment(Qt.AlignCenter)
        badge.setPixmap(icon("refresh", "#bc403c").pixmap(QSize(21, 21), self.devicePixelRatioF()))
        heading.addWidget(badge)
        heading.addWidget(_label("重新转写整条录音？", "redoHeading"), 1)
        layout.addLayout(heading)

        details = QFrame()
        details.setObjectName("redoDetails")
        info = QFormLayout(details)
        info.setContentsMargins(14, 11, 14, 11)
        info.setHorizontalSpacing(16)
        info.setVerticalSpacing(8)
        if title:
            name = _label("", "title")
            name.setTextFormat(Qt.PlainText)
            name.ensurePolished()
            name.setText(name.fontMetrics().elidedText(title, Qt.ElideRight, 254))
            name.setToolTip(f"<qt>{escape(title)}</qt>")
            info.addRow(_label("录音标题", "muted"), name)
        time = "   ·   ".join(filter(None, (stamp, duration)))
        info.addRow(_label("导入时间" if imported else "录音时间", "muted"), QLabel(time))
        info.addRow(_label("转写模型", "muted"), QLabel(config.TRANSCRIPTION_MODELS[model]))
        layout.addWidget(details)

        changes = QFormLayout()
        changes.setLabelAlignment(Qt.AlignLeft | Qt.AlignTop)
        changes.setHorizontalSpacing(16)
        changes.setVerticalSpacing(10)
        lost = "原始转写、润色稿和处理进度"
        if model == config.ASTRA_MODEL:
            lost += "\n本场讲话人标定和逐段修正"
        changes.addRow(_label("将清除", "redoLost"), QLabel(lost))
        changes.addRow(_label("将保留", "redoKept"), QLabel("录音、标题、讲话人库和另一模型的结果"))
        layout.addLayout(changes)
        layout.addWidget(_rule())

        actions = QHBoxLayout()
        actions.setSpacing(10)
        actions.addWidget(_label("此操作无法撤销", "muted"))
        actions.addStretch()
        cancel = QPushButton("取消")
        cancel.setMinimumWidth(78)
        cancel.setDefault(True)
        cancel.clicked.connect(self.reject)
        confirm = QPushButton("确认重新转写")
        confirm.setObjectName("redoConfirm")
        confirm.setAutoDefault(False)
        confirm.clicked.connect(self.accept)
        for button in (cancel, confirm):
            button.setCursor(Qt.PointingHandCursor)
            actions.addWidget(button)
        layout.addLayout(actions)
        cancel.setFocus()


class MainWindow(QMainWindow):
    visibility_changed = Signal(bool)  # the floating window hides while the main window is shown

    def __init__(self, controller: Controller):
        super().__init__()
        self.c = controller
        self.sessions: list[Path] = []
        self.quitting = False
        self.setWindowTitle("HoAh-lite")
        self.setWindowIcon(app_icon())
        available = self.screen().availableGeometry()
        self.resize(min(1120, available.width() - 32), min(752, available.height() - 56))
        self.setStyleSheet(MAIN_QSS)  # scoped to this window and its dialogs, not the floating bar
        self.image_dialog = ImageDialog(self)
        self._build()
        self._wire()
        self.refresh_key_status()
        self.refresh_sessions()

    # --- layout ----------------------------------------------------------------------

    def _build(self) -> None:
        root = QWidget()
        root.setObjectName("workspace")
        layout = QVBoxLayout(root)
        layout.setContentsMargins(18, 12, 18, 16)
        layout.setSpacing(14)

        top = QHBoxLayout()
        top.setSpacing(8)
        logo = _label("", "logo")
        logo.setFixedSize(34, 34)
        logo.setAlignment(Qt.AlignCenter)
        logo.setPixmap(icon("wave", "white").pixmap(QSize(24, 24), self.devicePixelRatioF()))
        top.addWidget(logo)
        top.addWidget(_label("HoAh-lite", "brand"))
        top.addSpacing(9)
        self.key_label = QLabel()
        top.addWidget(self.key_label)
        top.addStretch()
        self.setAcceptDrops(True)
        self._import_dialog: QFileDialog | None = None
        self._import_dir = Path.home() / "Downloads"
        self.import_btn = _button("import", "导入录音", "secondary", TEAL)
        self.import_btn.setShortcut(QKeySequence.Open)
        self.import_btn.setToolTip("选择本地音频或视频（Ctrl+O），也可以直接拖入窗口。每个文件单独导入。")
        self.import_btn.clicked.connect(self.choose_recordings)
        top.addWidget(self.import_btn)
        directory = _button("folder", "录音目录")
        directory.setToolTip(str(config.sessions_dir()))
        directory.clicked.connect(lambda: os.startfile(config.sessions_dir()))
        top.addWidget(directory)
        self.speakers_btn = _button("people", "讲话人")
        self.speakers_btn.setToolTip("试听 Astra 提取的片段，标定本场姓名，管理后续录音的参考样本")
        self.speakers_btn.clicked.connect(self.open_speakers)
        self.speakers_btn.setVisible(self.c.settings.transcription_model == config.ASTRA_MODEL)
        top.addWidget(self.speakers_btn)
        image_btn = _button("photo", "图片")
        image_btn.clicked.connect(self.open_images)
        top.addWidget(image_btn)
        settings_btn = _button("settings", "设置")
        settings_btn.clicked.connect(self.open_settings)
        top.addWidget(settings_btn)
        layout.addLayout(top)

        rec = QFrame()
        rec.setObjectName("recorder")
        rl = QHBoxLayout(rec)
        rl.setContentsMargins(20, 14, 20, 15)
        rl.setSpacing(16)
        self.record_btn = RecordButton(54)
        rl.addWidget(self.record_btn)
        timer = QVBoxLayout()
        timer.setSpacing(0)
        self.record_status = _label("点击开始录音", "caption")
        self.timer_label = _label("00:00:00", "timer")
        timer.addWidget(self.record_status)
        timer.addWidget(self.timer_label)
        rl.addLayout(timer)
        self.meter = LevelMeter(height=46)
        self.meter.setMinimumWidth(50)
        self.meter.setToolTip("录音时实时显示输入电平")
        rl.addWidget(self.meter, 1)
        rl.addSpacing(8)
        self.source_box = QComboBox()
        for key, label in SOURCES.items():
            self.source_box.addItem(label, key)
        self.source_box.setCurrentIndex(list(SOURCES).index(self.c.settings.source))
        self.model_box = QComboBox()
        for key, label in config.TRANSCRIPTION_MODELS.items():
            self.model_box.addItem(label, key)
        self.model_box.setCurrentIndex(self.model_box.findData(self.c.settings.transcription_model))
        self.model_box.setToolTip("传统转写按音轨输出。Astra 联合分析音轨，标注时间和说话人。\n"
                                  "两种模型分别保存进度和结果，切换不会发起请求。")
        for title, box in (("录音音源", self.source_box), ("转写模型", self.model_box)):
            col = QVBoxLayout()
            col.setSpacing(5)
            caption = _label(title, "caption")
            caption.setBuddy(box)
            box.setAccessibleName(title)
            col.addWidget(caption)
            col.addWidget(box)
            rl.addLayout(col)
        layout.addWidget(rec)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setHandleWidth(14)
        splitter.setChildrenCollapsible(False)
        left = QFrame()
        left.setObjectName("panel")
        left.setMinimumWidth(218)
        ll = QVBoxLayout(left)
        ll.setContentsMargins(9, 12, 9, 10)
        heading = QHBoxLayout()
        heading.setContentsMargins(8, 0, 8, 0)
        heading.addWidget(_label("录音会话", "title"))
        self.count_label = _label("0", "count")
        heading.addWidget(self.count_label)
        heading.addStretch()
        self.rename_btn = _button("edit", "改标题")
        self.rename_btn.setShortcut(QKeySequence("F2"))
        self.rename_btn.setToolTip("修改所选录音的标题（F2），也可以双击录音")
        heading.addWidget(self.rename_btn)
        ll.addLayout(heading)
        self.session_list = QListWidget()
        self.session_list.setObjectName("sessions")
        self.session_list.setAccessibleName("录音会话")
        self.session_list.setMouseTracking(True)
        self.session_list.setVerticalScrollMode(QListWidget.ScrollPerPixel)
        self.session_list.setItemDelegate(SessionDelegate(self.session_list))
        self.session_list.setContextMenuPolicy(Qt.CustomContextMenu)
        ll.addWidget(self.session_list)
        splitter.addWidget(left)

        right = QFrame()
        right.setObjectName("panel")
        rlay = QVBoxLayout(right)
        rlay.setContentsMargins(16, 13, 16, 13)
        rlay.setSpacing(10)
        actions = QHBoxLayout()
        self.transcribe_btn = _button("wave", "转写 / 继续", "primary", "white")
        self.redo_btn = _button("refresh", "全部重新转写", "danger", "#b53e3c")
        self.redo_btn.setToolTip("确认后清除当前模型的转写进度和稿件，从头转写")
        self.copy_btn = copy_btn = _button("copy", "复制")
        copy_btn.setMinimumWidth(83)
        folder_btn = _button("folder", "")
        folder_btn.setToolTip("打开当前会话文件夹")
        folder_btn.setAccessibleName("打开当前会话文件夹")
        copy_btn.setToolTip(COPY_HINT)
        self.transcribe_btn.setToolTip("用选中的模型转写。中断后跳过已完成的分段。")
        self.polish_btn = _button("spark", "润色 / 继续", "secondary", TEAL)
        self.polish_btn.setToolTip(
            f"用 {polisher.MODEL} 对原始转写只做润色和分段（修正错字、标点、去口头禅，不总结、不改写）。\n"
            "之前中断或失败时，只补做未完成的块；已有润色稿时会询问是否重新润色。")
        tabs = QFrame()
        tabs.setObjectName("tabs")
        toggle = QHBoxLayout(tabs)
        toggle.setContentsMargins(3, 3, 3, 3)
        toggle.setSpacing(2)
        self.view_buttons = {}
        self.view_group = QButtonGroup(self)
        self.view_group.setExclusive(True)
        for key, label in VIEWS.items():
            b = QPushButton(label)
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            self.view_group.addButton(b)
            self.view_buttons[key] = b
            toggle.addWidget(b)
        actions.addWidget(tabs)
        actions.addStretch()
        for b in (folder_btn, copy_btn, self.redo_btn, self.polish_btn, self.transcribe_btn):
            actions.addWidget(b)
        actions.setSpacing(6)
        self.view_buttons["raw"].setChecked(True)
        copy_btn.clicked.connect(self.copy_text)
        folder_btn.clicked.connect(self.open_folder)
        rlay.addLayout(actions)
        rlay.addWidget(_rule())

        self.error_banner = QLabel()
        self.error_banner.setObjectName("errorBanner")
        self.error_banner.setTextFormat(Qt.PlainText)
        self.error_banner.setWordWrap(True)
        self.error_banner.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.error_banner.hide()
        rlay.addWidget(self.error_banner)

        self.progress_label = QLabel("")
        self.progress_label.setObjectName("muted")
        self.progress_label.setTextFormat(Qt.PlainText)
        self.progress_label.setWordWrap(True)
        self.progress_label.hide()
        rlay.addWidget(self.progress_label)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setRange(0, 100)
        self.progress.hide()
        rlay.addWidget(self.progress)

        self.text = TranscriptView()
        self.text.setAcceptDrops(False)
        self.text.document().setDocumentMargin(6)
        self.text.copied.connect(self.show_copied)
        self.playback = PlaybackBar(self.text)
        self.playback.error.connect(self.show_error)
        self.correct_btn = _button("edit", "修正讲话人")
        self.correct_btn.setToolTip("点击一段话或选中多段后修正讲话人，也可在逐字稿中右键修正")
        self.correct_btn.clicked.connect(lambda: self.correct_speaker(self.text.selected_segments()))
        self.text.correct_speaker.connect(self.correct_speaker)
        self.text.timeline_changed.connect(self.update_correction_button)
        self.playback.layout().addWidget(self.correct_btn)
        self.review_bar = ReviewBar(self.text, self.playback)
        self.review_bar.correct.connect(self.correct_speaker)
        rlay.addWidget(self.review_bar)
        self._copy_reset = QTimer(self)
        self._copy_reset.setSingleShot(True)
        self._copy_reset.timeout.connect(self.reset_copy)
        self._live_timer = QTimer(self)  # coalesce streamed updates: redraw at most ~4 times a second
        self._live_timer.setSingleShot(True)
        self._live_timer.setInterval(250)
        self._live_timer.timeout.connect(self.render_live)
        self.pages = QStackedWidget()
        self.pages.addWidget(self.text)
        placeholder = QWidget()
        empty = QVBoxLayout(placeholder)
        empty.setSpacing(10)
        empty.setContentsMargins(24, 12, 24, 12)
        empty.addStretch()
        symbol = QLabel()
        symbol.setPixmap(icon("wave", TEAL).pixmap(QSize(40, 40), self.devicePixelRatioF()))
        empty.addWidget(symbol, 0, Qt.AlignCenter)
        self.empty_title = _label("", "title")
        empty.addWidget(self.empty_title, 0, Qt.AlignCenter)
        self.empty_detail = _label("", "muted")
        self.empty_detail.setAlignment(Qt.AlignCenter)
        self.empty_detail.setTextFormat(Qt.PlainText)
        self.empty_detail.setWordWrap(True)
        self.empty_detail.setTextInteractionFlags(Qt.TextSelectableByMouse)
        empty.addWidget(self.empty_detail)
        empty.addStretch()
        self.pages.addWidget(placeholder)
        rlay.addWidget(self.pages, 1)
        self.player_rule = _rule()
        rlay.addWidget(self.player_rule)
        rlay.addWidget(self.playback)
        splitter.addWidget(right)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([255, 815])
        layout.addWidget(splitter, 1)
        self.setCentralWidget(root)

    def _wire(self) -> None:
        c = self.c
        self.record_btn.clicked.connect(c.toggle_recording)
        self.source_box.currentIndexChanged.connect(lambda _i: c.set_source(self.source_box.currentData()))
        self.model_box.currentIndexChanged.connect(self.change_model)
        self.session_list.currentRowChanged.connect(lambda _r: self.show_selected())
        self.session_list.itemDoubleClicked.connect(lambda _item: self.rename_session())
        self.session_list.customContextMenuRequested.connect(self.session_menu)
        self.rename_btn.clicked.connect(self.rename_session)
        self.view_group.buttonClicked.connect(lambda _b: self.show_selected())
        self.transcribe_btn.clicked.connect(lambda: c.start_transcription(self.selected_session()))
        self.polish_btn.clicked.connect(self.polish)
        self.redo_btn.clicked.connect(self.redo)
        c.recording_changed.connect(self.on_recording_changed)
        c.tick.connect(self.on_tick)
        c.source_changed.connect(lambda s: self.source_box.setCurrentIndex(list(SOURCES).index(s)))
        c.transcribe_event.connect(self.on_event)
        c.sessions_changed.connect(self.refresh_sessions)
        c.notice.connect(lambda title, msg: QMessageBox.warning(self, title, msg))

    # --- error banner ------------------------------------------------------------------

    def show_error(self, message: str) -> None:
        self.error_banner.setText(message)
        self.error_banner.show()

    def clear_error(self) -> None:
        self.error_banner.clear()
        self.error_banner.hide()

    # --- controller events ----------------------------------------------------------------

    def on_recording_changed(self, recording: bool) -> None:
        if recording:
            self.playback.pause()
        self.playback.setEnabled(not recording)
        self.record_btn.set_recording(recording)
        self.record_status.setText("录音中 · 点击停止" if recording else "点击开始录音")
        self.source_box.setEnabled(not recording)
        if not recording:
            self.timer_label.setText("00:00:00")
            self.meter.set_level(0, False)

    def on_tick(self, elapsed: float, level: float) -> None:
        self.timer_label.setText(clock(elapsed, hours=True))
        self.meter.set_level(level, self.record_btn.recording)

    def on_event(self, event: dict) -> None:
        kind = event["type"]
        if kind == "clear":
            self.clear_error()
        elif kind == "rejected":
            self.show_error(event["text"])
        elif kind == "start":
            self._set_busy(True)
            mode = event.get("mode")
            self.progress_label.setText({"prepare": "正在合并录音分块…", "polish": "准备润色…"}.get(mode, "准备中…"))
            self.progress.setRange(0, 0 if mode in ("prepare", "import") else 100)
            self.progress.setValue(0)
            if mode in ("transcribe", "polish") and self.selected_session() == event["session"]:
                self.set_view("polished" if mode == "polish" else "raw")  # follow the step that is running
                self.render_live()
        elif kind == "imported":
            self._set_busy(False)
            self.progress.setRange(0, 100)
            self.progress_label.setText(event["text"])
            if event["session"]:
                self.set_view("raw")
                self.show_selected()
            if event["errors"]:
                self.show_error(self.c.last_error)
        elif kind == "prepared":
            self._set_busy(False)
            self.progress.setRange(0, 100)
            self.progress.setValue(0)
            self.progress_label.setText(f"录音已合并（{event['text']}），点击“转写 / 继续”开始转写。")
        elif kind == "stage":
            self.progress_label.setText(event["text"])
            self.progress.setRange(0, 0)  # indeterminate
        elif kind == "progress":
            pct = 100.0 * event["done"] / event["total"]
            self.progress_label.setText(f"{event['text']}　已完成 {pct:.0f}%")
            if event.get("busy"):
                self.progress.setRange(0, 0)
            else:
                self.progress.setRange(0, 100)
                self.progress.setValue(int(pct))
        elif kind in ("delta", "polished_delta"):
            if self.selected_session() == self.c.worker_session and not self._live_timer.isActive():
                self._live_timer.start()
        elif kind == "done":
            self._set_busy(False)
            self.progress.setRange(0, 100)
            self.progress.setValue(100)
            if event.get("mode") == "polish":
                self.progress_label.setText(f"润色完成，已保存到 {POLISHED_MD}；可在右侧切换“原始转写 / 润色稿”对照。")
            elif self.c.settings.transcription_model == config.ASTRA_MODEL:
                self.progress_label.setText("Astra 转写完成。点击“讲话人…”试听、标定或核对自动匹配的姓名。")
            else:
                self.progress_label.setText("转写完成，原始转写已保存到 transcript.md；需要润色时点击“润色 / 继续”。")
        elif kind == "error":
            self._set_busy(False)
            self.progress.setRange(0, 100)
            self.progress.setValue(0)
            if self.c.mode == "prepare":
                self.progress_label.setText("合并/切分失败，录音分块已保留；点击“转写 / 继续”会重新尝试。")
            elif self.c.mode == "polish":
                self.progress_label.setText("润色失败；已润色的块都已保存，点击“润色 / 继续”只补做剩下的块。")
            else:
                self.progress_label.setText("转写失败，已完成的部分已保存；修正后点击“转写 / 继续”会从失败处接着转。")
            self.show_error(event["text"])

    def _set_busy(self, busy: bool) -> None:
        self.progress.setVisible(busy)
        self.progress_label.show()
        for b in (self.import_btn, self.transcribe_btn, self.polish_btn, self.redo_btn, self.model_box, self.speakers_btn):
            b.setEnabled(not busy)

    def change_model(self) -> None:
        self.c.settings.transcription_model = self.model_box.currentData()
        self.speakers_btn.setVisible(self.c.settings.transcription_model == config.ASTRA_MODEL)
        self.c.save_settings()
        self.c.transcribe_event.emit({"type": "clear"})
        self.progress_label.clear()
        self.progress_label.hide()
        self.progress.setValue(0)
        self.set_view("raw")
        self.refresh_sessions()

    def view(self) -> str:
        return next(k for k, b in self.view_buttons.items() if b.isChecked())

    def set_view(self, key: str) -> None:
        self.view_buttons[key].setChecked(True)

    # --- sessions ----------------------------------------------------------------------------

    def choose_recordings(self):
        if self._import_dialog is not None:
            self._import_dialog.showNormal()
            self._import_dialog.raise_()
            self._import_dialog.activateWindow()
            return

        # SoundCard initializes COM as MTA. Avoid the Windows shell picker and
        # its blocking modal loop on the GUI thread.
        dialog = QFileDialog(self, "", str(self._import_dir))
        dialog.setOptions(QFileDialog.DontUseNativeDialog | QFileDialog.DontUseCustomDirectoryIcons)
        dialog.setWindowTitle("导入录音（可多选）")
        dialog.setFileMode(QFileDialog.ExistingFiles)
        dialog.setNameFilter(FILE_FILTER)
        dialog.setViewMode(QFileDialog.List)
        dialog.setLabelText(QFileDialog.LookIn, "位置")
        dialog.setLabelText(QFileDialog.FileName, "文件名")
        dialog.setLabelText(QFileDialog.FileType, "文件类型")
        dialog.setLabelText(QFileDialog.Accept, "导入")
        dialog.setLabelText(QFileDialog.Reject, "取消")
        dialog.finished.connect(self._finish_import_dialog)
        self._import_dialog = dialog
        dialog.show()

    def _finish_import_dialog(self, result):
        dialog = self._import_dialog
        self._import_dialog = None
        files = dialog.selectedFiles() if result == QDialog.Accepted else []
        dialog.deleteLater()
        if files:
            self._import_dir = Path(files[0]).parent
            self.c.import_recordings([Path(name) for name in files])

    def dragEnterEvent(self, event):
        urls = event.mimeData().urls()
        if (self.import_btn.isEnabled() and event.possibleActions() & Qt.CopyAction
                and urls and all(url.isLocalFile() for url in urls)
                and any(Path(url.toLocalFile()).suffix.lower() in EXTENSIONS for url in urls)):
            event.setDropAction(Qt.CopyAction)
            event.accept()

    def dropEvent(self, event):
        if not self.import_btn.isEnabled() or not (event.possibleActions() & Qt.CopyAction):
            return
        paths = [Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()]
        if paths:
            event.setDropAction(Qt.CopyAction)
            event.accept()
            self.c.import_recordings(paths)

    def refresh_sessions(self, select: Path | None = None) -> None:
        current = select or self.selected_session()
        root = config.sessions_dir()
        self.sessions = sorted((p for p in root.iterdir() if p.is_dir()), reverse=True)
        self.count_label.setText(str(len(self.sessions)))
        self.session_list.blockSignals(True)
        self.session_list.clear()
        for session in self.sessions:
            meta = read_meta(session)
            status = meta.get("status", "recorded")
            model = self.c.settings.transcription_model
            output = result_dir(session, model)
            if model == config.ASTRA_MODEL and status != "recording":
                status = read_meta(output).get("status", "recorded")
                if status != "error":
                    status = "transcribed" if (output / "transcript.md").exists() else "recorded"
            if session == self.c.worker_session and self.c.is_busy:
                status = {"prepare": "preparing", "polish": "polishing"}.get(self.c.mode, "transcribing")
            secs = meta.get("duration_sec")
            length = clock(secs, hours=True) if secs else ""
            label = STATUS_LABELS.get(status, status)
            if status == "transcribed":
                label = "已转写 · 已润色" if (output / POLISHED_MD).exists() else "已转写 · 未润色"
            try:
                stamp = datetime.strptime(session.name[:15], "%Y%m%d-%H%M%S").strftime("%Y-%m-%d   %H:%M:%S")
            except ValueError:
                stamp = session.name
            item = QListWidgetItem()
            fallback = Path(meta.get("imported_file", "")).stem
            self._set_session_item(item, read_title(session) or fallback, stamp, length, status, label)
            self.session_list.addItem(item)
        if current in self.sessions:
            self.session_list.setCurrentRow(self.sessions.index(current))
        elif self.sessions:
            self.session_list.setCurrentRow(0)
        self.session_list.blockSignals(False)
        self.show_selected()

    def selected_session(self) -> Path | None:
        row = self.session_list.currentRow()
        return self.sessions[row] if 0 <= row < len(self.sessions) else None

    @staticmethod
    def _set_session_item(item, title, stamp, length, status, label):
        item.setData(Qt.UserRole, (title, stamp, length, status, label))
        item.setText("  ".join(filter(None, (title, stamp, length, label))))
        item.setToolTip(f"<qt>{escape(item.text())}<br>双击或按 F2 修改标题</qt>")

    def session_menu(self, pos):
        item = self.session_list.itemAt(pos)
        if item is None:
            return
        self.session_list.setCurrentItem(item)
        session = self.selected_session()
        menu = QMenu(self)
        rename = menu.addAction(icon("edit"), "修改录音标题…")
        action = menu.exec(self.session_list.viewport().mapToGlobal(pos))
        if action == rename and self.selected_session() == session:
            self.rename_session()
        menu.deleteLater()

    def rename_session(self):
        session = self.selected_session()
        if session is None:
            return
        title, stamp, *_ = self.session_list.currentItem().data(Qt.UserRole)
        dialog = QInputDialog(self)
        dialog.setWindowTitle("修改录音标题")
        fallback = Path(read_meta(session).get("imported_file", "")).stem
        when, default = ("导入时间", "文件名") if fallback else ("录音时间", "时间")
        dialog.setLabelText(f"{when}  {stamp}\n清空标题并保存可恢复{default}显示。")
        dialog.setTextValue(title)
        editor = dialog.findChild(QLineEdit)
        editor.setMinimumWidth(340)
        editor.setPlaceholderText("输入录音标题")
        editor.setClearButtonEnabled(True)
        dialog.setOkButtonText("保存")
        dialog.setCancelButtonText("取消")
        accepted = dialog.exec()
        new_title = dialog.textValue().strip()
        dialog.deleteLater()
        if not accepted or new_title == read_title(session):
            return
        try:
            write_title(session, new_title)
        except OSError as exc:
            QMessageBox.warning(self, "修改录音标题", f"标题保存失败，请重试。\n{exc}")
            return
        # Background processing may have rebuilt the list while the editor was open.
        if session in self.sessions:
            item = self.session_list.item(self.sessions.index(session))
            self._set_session_item(item, new_title or fallback, *item.data(Qt.UserRole)[1:])
            if self.selected_session() == session:
                self._update_window_title()

    def _update_window_title(self):
        item = self.session_list.currentItem()
        title = item.data(Qt.UserRole)[0] if item else ""
        self.setWindowTitle(f"{title} · HoAh-lite" if title else "HoAh-lite")

    def show_hint(self, title: str, detail: str) -> None:
        self.text.setPlainText("")
        self.empty_title.setText(title)
        self.empty_detail.setText(detail)
        self.pages.setCurrentIndex(1)
        self.copy_btn.setEnabled(False)

    def show_selected(self) -> None:
        session = self.selected_session()
        self.rename_btn.setEnabled(session is not None)
        self._update_window_title()
        self.playback.load(session)
        self.player_rule.setVisible(bool(self.playback.paths))
        self.pages.setCurrentIndex(0)
        self.copy_btn.setEnabled(True)
        if session is None:
            self.show_hint("还没有录音", "点击左上方的圆形按钮开始录音，或将已有录音拖入窗口。")
            return
        model = self.c.settings.transcription_model
        output = result_dir(session, model)
        raw, polished = output / "transcript.md", output / POLISHED_MD
        live = session == self.c.worker_session and self.c.is_busy
        view = self.view()
        if live and (self.c.mode == "transcribe" and view == "raw" or self.c.mode == "polish" and view == "polished"):
            self.render_live()
            return
        if view == "polished":
            if polished.exists():
                self.text.setPlainText(polished.read_text(encoding="utf-8"))
            elif raw.exists():
                self.show_hint("等待润色", f"点击“润色 / 继续”，使用 {polisher.MODEL} 校对原始转写。")
            else:
                self.show_hint("暂无润色稿", "请先完成原始转写。")
            return
        if raw.exists():
            self.text.setPlainText(raw.read_text(encoding="utf-8"))
            return
        meta = read_meta(session)
        imported = meta.get("imported_file")
        if model == config.ASTRA_MODEL and meta.get("status") != "recording":
            meta = read_meta(output)
        status = meta.get("status")
        if status == "recording":
            hint = "点击上方红色按钮停止录音。"
        elif status == "preparing":
            hint = "正在合并和切分录音…"
        else:
            hint = f"点击“转写 / 继续”，用 {self.model_box.currentText()} 处理这段录音。"
            if imported:
                hint = f"已导入 {imported}\n" + hint
            for other, label in config.TRANSCRIPTION_MODELS.items():
                if other != model and (result_dir(session, other) / "transcript.md").exists():
                    hint += f"\n\n已有 {label} 的转写稿，切换模型即可查看。"
        if meta.get("last_error"):
            hint += f"\n\n上次转写失败：{meta['last_error']}"
        self.show_hint(STATUS_LABELS.get(status, "待转写"), hint)

    def render_live(self) -> None:
        session = self.selected_session()
        if session is None or session != self.c.worker_session:  # worker_session is cleared when the run ends
            return
        if self.c.mode == "polish":  # polished paragraphs appear as chunks finish, in order
            if self.view() != "polished":
                return
            blocks = [txt for txt in self.c.live_polished.values() if txt]
            text = "\n\n".join(blocks) if blocks else "正在润色，第一块完成后这里会显示润色稿…"
        else:
            if self.view() != "raw":
                return
            blocks = [f"【{TRANSCRIPT_LABELS[t]}】\n{txt}" for t, txt in self.c.live_text.items() if txt]
            text = "\n\n".join(blocks) if blocks else "转写中…"
        self.pages.setCurrentIndex(0)
        self.copy_btn.setEnabled(True)
        self.text.set_text_preserving(text, follow_end=True)

    # --- actions -----------------------------------------------------------------------------------

    def redo(self) -> None:
        session = self.selected_session()
        if session is None:
            self.show_error("请先选择要重新转写的录音。")
            return
        title, stamp, duration, *_ = self.session_list.currentItem().data(Qt.UserRole)
        model = self.model_box.currentData()
        prompt = RedoDialog(self, title, stamp, duration, model, imported=bool(read_meta(session).get("imported_file")))
        confirmed = prompt.exec() == QDialog.Accepted
        prompt.deleteLater()
        if confirmed and self.model_box.currentData() == model:
            self.c.start_transcription(session, redo=True)

    def polish(self) -> None:
        session = self.selected_session()
        redo = False
        if session and (result_dir(session, self.c.settings.transcription_model) / POLISHED_MD).exists():
            answer = QMessageBox.question(
                self, "重新润色", "这个会话已经有润色稿。要丢弃它并重新润色吗？\n（原始转写不受影响）")
            if answer != QMessageBox.Yes:
                return
            redo = True
        self.c.start_polish(session, redo=redo)

    def copy_text(self) -> None:
        self.text.copy_all()

    def show_copied(self, chars: int) -> None:
        self.copy_btn.setIcon(icon("check", TEAL))
        self.copy_btn.setText("已复制")
        self.copy_btn.setToolTip(f"已复制 {chars} 字")
        self._copy_reset.start(1800)

    def reset_copy(self) -> None:
        self.copy_btn.setIcon(icon("copy"))
        self.copy_btn.setText("复制")
        self.copy_btn.setToolTip(COPY_HINT)

    def open_folder(self) -> None:
        session = self.selected_session()
        if session:
            output = result_dir(session, self.c.settings.transcription_model)
            os.startfile(output if output.is_dir() else session)
        else:
            os.startfile(config.sessions_dir())

    def refresh_key_status(self) -> None:
        key, source = config.get_api_key()
        self.key_label.setText("●  API 已配置" if key else "●  API 未配置")
        self.key_label.setToolTip(f"OpenAI API Key 已设置（{source}）" if key else "点击设置填写 OpenAI API Key")
        color, background = ("#08746b", "#dff3ee") if key else ("#925614", "#fff0d6")
        self.key_label.setStyleSheet(f"color: {color}; background: {background}; font-size: 9pt;"
                                     "padding: 4px 10px; border-radius: 11px;")

    def open_settings(self) -> None:
        SettingsDialog(self).exec()
        self.refresh_key_status()

    def open_speakers(self) -> None:
        self.playback.pause()
        try:
            dialog = SpeakerDialog(self.selected_session(), self)
            dialog.exec()
            dialog.deleteLater()
            self.show_selected()
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.show_error(f"无法打开讲话人库：{exc}")

    def update_correction_button(self) -> None:
        session = self.selected_session()
        available = (session is not None and self.c.settings.transcription_model == config.ASTRA_MODEL
                     and not (self.c.is_busy and self.c.worker_session == session)
                     and any(c.segment for c in self.text.timeline.rows))
        self.correct_btn.setVisible(available)
        self.review_bar.load(result_dir(session, config.ASTRA_MODEL) if available else None)

    def correct_speaker(self, segments: list[str]) -> None:
        session = self.selected_session()
        if not session or self.c.settings.transcription_model != config.ASTRA_MODEL:
            return
        if self.c.is_busy and session == self.c.worker_session:
            QMessageBox.information(self, "修正讲话人", "请等本场转写或润色完成后再修正。")
            return
        if not segments:
            QMessageBox.information(self, "修正讲话人", "请先点击一条发言或选中多条发言，也可右键点击发言修正。")
            return
        self.playback.pause()
        bar = self.text.verticalScrollBar()
        position = bar.value()
        try:
            dialog = SegmentDialog(result_dir(session, config.ASTRA_MODEL), segments, self)
            if dialog.exec() and self.selected_session() == session:
                self.show_selected()
                bar.setValue(position)
            dialog.deleteLater()
        except (OSError, ValueError) as exc:
            self.show_error(f"无法修正讲话人：{exc}")

    def open_images(self) -> None:
        self.image_dialog.showNormal()
        self.image_dialog.raise_()
        self.image_dialog.activateWindow()

    def show_and_raise(self) -> None:
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.visibility_changed.emit(True)

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        self.visibility_changed.emit(False)

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.WindowStateChange:  # minimised counts as hidden
            self.visibility_changed.emit(self.isVisible() and not self.isMinimized())

    def closeEvent(self, event) -> None:
        self.playback.pause()
        # Closing the main window keeps the app (floating window + tray) running,
        # except when the app itself is quitting (Qt 6 quit() closes every window first).
        if self.quitting:
            event.accept()
            return
        event.ignore()
        self.hide()


class SettingsDialog(QDialog):
    key_checked = Signal(str, bool)

    def __init__(self, main: MainWindow):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("设置")
        self.resize(700, min(660, self.screen().availableGeometry().height() - 56))
        s = main.c.settings
        layout = QVBoxLayout(self)

        key_box = QGroupBox("OpenAI API Key")
        kl = QVBoxLayout(key_box)
        self.key_state = QLabel()
        kl.addWidget(self.key_state)
        row = QHBoxLayout()
        self.key_edit = QLineEdit()
        self.key_edit.setEchoMode(QLineEdit.Password)
        self.key_edit.setPlaceholderText("粘贴新的 sk-… Key 后点击“保存 / 替换”")
        row.addWidget(self.key_edit, 1)
        show = QCheckBox("显示")
        show.toggled.connect(lambda on: self.key_edit.setEchoMode(QLineEdit.Normal if on else QLineEdit.Password))
        row.addWidget(show)
        kl.addLayout(row)
        buttons = QHBoxLayout()
        for text, slot, role in (("保存 / 替换 Key", self.save_key, "secondary"),
                                 ("删除 Key", self.delete_key, "danger"), ("测试 Key", self.test_key, "")):
            b = QPushButton(text)
            b.setObjectName(role)
            b.clicked.connect(slot)
            buttons.addWidget(b)
        buttons.addStretch()
        kl.addLayout(buttons)
        self.key_msg = QLabel()
        self.key_msg.setWordWrap(True)
        kl.addWidget(self.key_msg)
        layout.addWidget(key_box)
        self.key_checked.connect(self._show_key_result)
        self.refresh_key_state()

        form = QFormLayout()
        form.setVerticalSpacing(10)
        self.lang_edit = QLineEdit(s.languages)
        self.lang_edit.setPlaceholderText("zh-cn, en")
        form.addRow("语言（逗号分隔）", self.lang_edit)
        self.context_edit = QPlainTextEdit(s.context)
        self.context_edit.setFixedHeight(100)
        form.addRow("场景说明（prompt）", self.context_edit)
        self.vocab_edit = QPlainTextEdit(s.vocabulary)
        self.vocab_edit.setPlaceholderText("每行一个词，例如：\nKubernetes\nPHS Epic\nJIRA")
        form.addRow("自定义词汇\n（每行一个）", self.vocab_edit)
        hint = QLabel("两种转写模型共用语言、场景和词汇。传统转写使用 keywords，Astra 用词表核对拼写。"
                      "词汇去重后最多取 100 个，自动去掉尖括号。")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        form.addRow("", hint)
        self.autostart = QCheckBox("开机自动启动（只显示悬浮窗，主窗口不弹出）")
        self.autostart.setChecked(config.is_autostart_enabled())
        form.addRow("", self.autostart)
        layout.addLayout(form, 1)

        bottom = QHBoxLayout()
        bottom.addStretch()
        save = QPushButton("保存")
        save.setObjectName("primary")
        save.clicked.connect(self.save)
        cancel = QPushButton("取消")
        cancel.clicked.connect(self.reject)
        bottom.addWidget(save)
        bottom.addWidget(cancel)
        layout.addLayout(bottom)

    def refresh_key_state(self) -> None:
        key, source = config.get_api_key()
        self.key_state.setText(f"当前：{config.mask_key(key)}（来自{source}）" if key else "当前：未设置")
        self.main.refresh_key_status()

    def _msg(self, text: str, ok: bool | None = None) -> None:
        color = "" if ok is None else ("color:#1e8449;" if ok else "color:#d0392f;")
        self.key_msg.setStyleSheet(color)
        self.key_msg.setText(text)

    def save_key(self) -> None:
        try:
            config.set_api_key(self.key_edit.text())
        except Exception as exc:
            self._msg(f"保存失败：{exc}", False)
            return
        self.key_edit.clear()
        self._msg("已保存到 Windows 凭据管理器，下次 OpenAI 请求时生效。", True)
        self.refresh_key_state()

    def delete_key(self) -> None:
        removed = config.delete_api_key()
        self._msg("已从凭据管理器删除。" if removed else "凭据管理器里没有保存的 Key。")
        self.refresh_key_state()

    def test_key(self) -> None:
        key = self.key_edit.text().strip() or config.get_api_key()[0]
        if not key:
            self._msg("没有可测试的 Key。", False)
            return
        self._msg("测试中…")

        def work() -> None:
            try:
                self.key_checked.emit(check_api_key(key), True)
            except TranscribeError as exc:
                self.key_checked.emit(f"测试失败：{exc}", False)

        threading.Thread(target=work, daemon=True).start()

    def _show_key_result(self, text: str, ok: bool) -> None:
        self._msg(text, ok)

    def save(self) -> None:
        s = self.main.c.settings
        s.languages = self.lang_edit.text().strip()
        s.context = self.context_edit.toPlainText().strip() or config.DEFAULT_CONTEXT
        s.vocabulary = self.vocab_edit.toPlainText().strip()
        self.main.c.save_settings()
        try:
            if self.autostart.isChecked() != config.is_autostart_enabled():
                config.set_autostart(self.autostart.isChecked())
        except OSError as exc:
            QMessageBox.critical(self, "开机自启设置失败", str(exc))
            return
        self.accept()
