"""Astra-only navigation and local review of speaker conflicts."""

from __future__ import annotations

import threading

from PySide6.QtCore import Signal, Qt
from PySide6.QtWidgets import (
    QComboBox, QDialog, QFrame, QHBoxLayout, QLabel, QMessageBox, QProgressBar, QPushButton,
    QSizePolicy, QVBoxLayout,
)

from . import speakers, transcriber, voice_index
from .theme import TEAL, icon
from .widgets import clock


class _ReviewTask(QDialog):
    progress = Signal(int, int)
    done = Signal(str)

    def __init__(self, output, parent):
        super().__init__(parent)
        self.setWindowTitle("逐段声纹复核")
        self.setMinimumWidth(400)
        self.output = output
        self.cancelled = threading.Event()
        self.error = ""
        self.label = QLabel("正在载入 ERes2NetV2 和本地声纹库…")
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)
        self.cancel = QPushButton("取消")
        self.cancel.clicked.connect(self.reject)
        layout = QVBoxLayout(self)
        for w in (self.label, self.bar, self.cancel):
            layout.addWidget(w)
        self.progress.connect(self.update_progress)
        self.done.connect(self.finish)

    def reject(self):
        self.cancelled.set()
        self.cancel.setEnabled(False)
        self.cancel.setText("正在取消…")

    def update_progress(self, current, total):
        self.label.setText(f"正在本机复核语段 {current} / {total}")
        self.bar.setRange(0, max(1, total))
        self.bar.setValue(current)

    def run(self):
        def report(current, total):
            if self.cancelled.is_set():
                raise InterruptedError()
            self.progress.emit(current, total)
        try:
            speakers.review_session(self.output, report)
        except InterruptedError:
            self.done.emit("")
        except Exception as exc:
            self.done.emit(str(exc))
        else:
            self.done.emit("")

    def finish(self, error):
        self.error = error
        self.accept()


class ReviewBar(QFrame):
    correct = Signal(object)

    def __init__(self, view, playback):
        super().__init__()
        self.view = view
        self.playback = playback
        self.output = None
        self.setObjectName("review")
        self.start = QPushButton(icon("wave", TEAL), "逐段声纹复核")
        self.start.setObjectName("quiet")
        self.start.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.start.clicked.connect(self.run_review)
        self.start.setToolTip("在本机逐段比对已启用的声纹，不上传录音，不自动改名")
        self.status = QLabel()
        self.status.setObjectName("muted")
        self.status.setTextFormat(Qt.PlainText)
        self.status.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Preferred)
        self.list = QComboBox()
        self.list.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.list.setMinimumWidth(105)
        self.list.setAccessibleName("待确认的语段")
        self.list.currentTextChanged.connect(self.list.setToolTip)
        self.list.activated.connect(self.locate)
        self.listen = QPushButton("回听")
        self.listen.clicked.connect(self.listen_current)
        self.resolve = QPushButton("处理…")
        self.resolve.setObjectName("primary")
        self.resolve.clicked.connect(lambda: self.correct.emit([self.list.currentData()]))
        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 4, 8, 4)
        layout.setSpacing(8)
        for widget in (self.start, self.status, self.list, self.listen, self.resolve):
            layout.addWidget(widget, int(widget is self.list))
        self.hide()

    def load(self, output):
        previous = self.list.currentIndex() if output == self.output else 0
        self.output = output
        self.setVisible(output is not None)
        if output is None:
            return
        state = transcriber.load_state(output)
        review = state.get("segment_review", {})
        items = speakers.review_items(state)
        self.list.clear()
        for cue in self.view.timeline.rows:
            item = items.get(cue.segment)
            if item:
                best = item["suggestion"]
                current = item["current"] or item["label"]
                line = (f"{current} → {best['name']}   {clock(cue.start/1000)}"
                        f"   ({cue.segment})   {best['score']:.3f}")
                self.list.addItem(line, cue.segment)
        n = self.list.count()
        self.list.setCurrentIndex(min(max(0, previous), n-1))
        self.layout().setStretch(1, int(n == 0))
        for widget in (self.list, self.listen, self.resolve):
            widget.setVisible(n > 0)
        checked = review.get("checked", 0)
        skipped = "，".join(f"{k} {v}" for k, v in review.get("skipped", {}).items())
        self.status.setToolTip((f"已核对 {checked} 段。\n" if review else "")
                               + "红色为归属冲突，黄色为未匹配姓名的候选。分数为相似度。"
                               + (f"\n已跳过 {skipped}" if skipped else ""))
        if n:
            text = f"待确认 {n} 段"
        elif review:
            text = f"已核对 {checked} 段 · 无待确认语段"
        elif not voice_index.model_path().is_file():
            text = "请在“讲话人 → 讲话人库”安装 ERes2NetV2"
        else:
            text = "用本地讲话人库检查逐段归属"
        self.status.setText(text)
        self.view.mark_review(items)
        self.playback.sync()

    def locate(self):
        key = self.list.currentData()
        cue = next((c for c in self.view.timeline.rows if c.segment == key), None)
        if cue:
            self.playback.pause()
            self.playback.slider.setValue(cue.start)
            block = self.view.document().findBlockByNumber(cue.first)
            self.view.verticalScrollBar().setValue(max(0, block.firstLineNumber() - 2))

    def listen_current(self):
        self.locate()
        self.playback.toggle()

    def run_review(self):
        self.playback.pause()
        task = _ReviewTask(self.output, self)
        threading.Thread(target=task.run, name="speaker-review", daemon=True).start()
        task.exec()
        if task.error:
            QMessageBox.warning(self, "逐段声纹复核", task.error)
        elif self.output == task.output:
            self.load(self.output)
            if self.list.count() and not task.cancelled.is_set():
                self.locate()
        task.deleteLater()
