"""Small painted widgets and the shared colour theme."""

from __future__ import annotations

import re
from collections import deque

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QKeySequence, QPainter, QPixmap, QTextCursor, QTextFormat
from PySide6.QtGui import QFont, QSyntaxHighlighter, QTextCharFormat
from PySide6.QtWidgets import QAbstractButton, QPlainTextEdit, QStyle, QStyledItemDelegate, QTextEdit, QWidget

from . import clipboard
from .theme import MENU_QSS, MUTED, TEAL, TEXT
from .timeline import Timeline

ACCENT = QColor(TEAL)
RECORD = QColor("#f35858")
ERROR = "#c23932"
SUCCESS = "#087654"


class SessionDelegate(QStyledItemDelegate):
    """Keep recording time visible under a custom title."""

    def sizeHint(self, option, index):
        lines = 3 if index.data(Qt.UserRole)[0] else 2
        return QSize(195, max(20, option.fontMetrics.height()) * lines + 26)

    def paint(self, painter, option, index):
        title, stamp, duration, status, label = index.data(Qt.UserRole)
        selected = option.state & QStyle.State_Selected
        hovered = option.state & QStyle.State_MouseOver
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing)
        rect = option.rect.adjusted(1, 2, -1, -2)
        painter.setPen(Qt.NoPen)
        if selected or hovered:
            painter.setBrush(QColor("#e0f4f1" if selected else "#f2f6fa"))
            painter.drawRoundedRect(rect, 8, 8)
        if selected:
            painter.setBrush(ACCENT)
            painter.drawRoundedRect(rect.left(), rect.center().y() - 13, 3, 26, 1.5, 1.5)
        row = rect.adjusted(13, 6, -12, -6)
        row.setHeight(row.height() // (3 if title else 2))
        font = QFont(option.font)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor("#076a65" if selected else TEXT))
        painter.drawText(row, Qt.AlignVCenter, painter.fontMetrics().elidedText(title or stamp, Qt.ElideRight, row.width()))
        row.translate(0, row.height())
        color = {"recording": ERROR, "error": ERROR, "transcribed": TEAL, "recorded": MUTED}.get(status, "#4263bc")
        font.setBold(False)
        font.setPointSizeF(9)
        painter.setFont(font)
        painter.setPen(QColor(MUTED))
        if title:
            painter.drawText(row, Qt.AlignVCenter, painter.fontMetrics().elidedText(stamp, Qt.ElideRight, row.width()))
            row.translate(0, row.height())
        painter.drawText(row, Qt.AlignRight | Qt.AlignVCenter, duration)
        width = row.width() - painter.fontMetrics().horizontalAdvance(duration) - 17
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(color))
        painter.drawEllipse(row.left(), row.center().y() - 2, 6, 6)
        painter.setPen(QColor(color))
        painter.drawText(row.adjusted(11, 0, 0, 0), Qt.AlignVCenter,
                         painter.fontMetrics().elidedText(label, Qt.ElideRight, width))
        painter.restore()


class TranscriptColors(QSyntaxHighlighter):
    """Style document blocks without changing selection, copy or timestamp offsets."""
    header = re.compile(
        r"^(\[\d+:\d\d:\d\d[^\]]*\])\s*"
        r"(?:([SC](\d{1,8})|SOUND|UNKNOWN)(?:【[^】]*】)?(?= \(\d+\) · ))?"
    )
    palette = ("#097971", "#445dbc", "#924aaa", "#99591b", "#126f9c", "#b14065")

    @staticmethod
    def style(color, size, bold=False):
        fmt = QTextCharFormat()
        fmt.setForeground(QColor(color))
        fmt.setFontPointSize(size)
        if bold:
            fmt.setFontWeight(QFont.Bold)
        return fmt

    def highlightBlock(self, text):
        if not text:
            return
        if text.startswith("#"):
            self.setFormat(0, len(text), self.style("#19334d", 12, True))
        elif text.startswith(">"):
            self.setFormat(0, len(text), self.style(MUTED, 9.5))
        elif match := self.header.match(text):
            self.setFormat(0, len(match[1]), self.style(MUTED, 9.5))
            if match[2]:
                self.setFormat(match.end(), len(text) - match.end(), self.style(MUTED, 9))
                color = self.palette[(int(match[3]) - 1) % len(self.palette)] if match[3] else MUTED
                self.setFormat(match.start(2), match.end() - match.start(2), self.style(color, 10, True))
        elif "〔备注" in text:
            offset = text.index("〔备注")
            self.setFormat(offset, len(text) - offset, self.style("#8a6428", 9.5))


class RecordButton(QAbstractButton):
    """Round button: teal dot when idle, red rounded square while recording."""

    def __init__(self, diameter: int = 44, parent: QWidget | None = None):
        super().__init__(parent)
        self.diameter = diameter
        self.recording = False
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedSize(diameter, diameter)
        self.set_recording(False)

    def set_recording(self, recording: bool) -> None:
        self.recording = recording
        self.setToolTip("停止录音" if recording else "开始录音")
        self.setAccessibleName(self.toolTip())
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(self.diameter, self.diameter)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        idle = QColor("#3fdfc6") if self.diameter >= 40 else ACCENT
        color = RECORD if self.recording else idle
        if not self.isEnabled():
            color = QColor(color.red(), color.green(), color.blue(), 110)
        ring = QColor(color)
        ring.setAlpha(60 if self.underMouse() else 35)
        d = self.diameter
        p.setPen(Qt.NoPen)
        p.setBrush(ring)
        p.drawEllipse(QRectF(0, 0, d, d))
        p.setBrush(color)
        if self.recording:
            s = d * 0.36
            p.drawRoundedRect(QRectF((d - s) / 2, (d - s) / 2, s, s), d * 0.06, d * 0.06)
        else:
            s = d * 0.46
            p.drawEllipse(QRectF((d - s) / 2, (d - s) / 2, s, s))


class LevelMeter(QWidget):
    def __init__(self, parent: QWidget | None = None, height: int = 6):
        super().__init__(parent)
        self.level = 0.0
        self.recording = False
        self.setFixedHeight(height)
        self.history = deque(maxlen=512)

    def set_level(self, level: float, recording: bool) -> None:
        self.level = max(0.0, min(1.0, level))
        self.recording = recording
        if recording:
            self.history.append(self.level)
        else:
            self.history.clear()
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        count = self.width() // 5
        values = list(self.history)
        for i in range(count):
            index = len(values) - count + i
            level = values[index] if index >= 0 else 0
            h = 3 + min(1.0, level ** .55) * (self.height() - 3)
            p.setBrush(QColor("#58dfce" if level > 0 else "#53808d"))
            p.drawRoundedRect(QRectF(i * 5, (self.height() - h) / 2, 2.6, h), 1.3, 1.3)


class TranscriptView(QPlainTextEdit):
    """Read-only text box whose Ctrl+C / context-menu copy writes the clipboard immediately."""

    copied = Signal(int)  # number of characters copied
    jump = Signal(int)
    timeline_changed = Signal()
    correct_speaker = Signal(object)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setObjectName("transcript")
        self.highlighter = TranscriptColors(self.document())
        self.timeline = Timeline("")
        self._active = []
        self._target = None
        self._play_marks = []
        self._review_marks = []

    def setPlainText(self, text: str) -> None:
        super().setPlainText(text)
        self.timeline = Timeline(text)
        self._active = []
        self._target = None
        self._play_marks = []
        self._review_marks = []
        self.setExtraSelections([])
        self.timeline_changed.emit()

    def mouseDoubleClickEvent(self, event) -> None:
        row = self.cursorForPosition(event.position().toPoint()).blockNumber()
        cue = self.timeline.at_row(row)
        if cue and event.button() == Qt.LeftButton:
            self.jump.emit(cue.start)
            return
        super().mouseDoubleClickEvent(event)

    def follow_time(self, ms: int, track: str | None, follow: bool, force=False) -> None:
        active = self.timeline.active(ms, track)
        target = (active[0] if active[0].track else active[-1]) if active else self.timeline.near_gap(ms)
        if active == self._active and target == self._target and not force:
            return
        self._active = active
        self._target = target
        selections = []
        for cue in active:
            # Traditional transcripts can contain a whole meeting in one paragraph.
            last = cue.first if cue.track else cue.last
            for row in range(cue.first, last + 1):
                section = QTextEdit.ExtraSelection()
                section.cursor = QTextCursor(self.document().findBlockByNumber(row))
                if cue.track:
                    section.cursor.movePosition(QTextCursor.Right, QTextCursor.KeepAnchor, 10)
                section.format.setBackground(QColor("#d8f6ee"))
                section.format.setProperty(QTextFormat.FullWidthSelection, not cue.track)
                selections.append(section)
        self._play_marks = selections
        self.setExtraSelections(self._play_marks + self._review_marks)
        if not target or not follow or self.textCursor().hasSelection():
            return
        # Scroll without moving the user's text cursor or stealing keyboard focus.
        block = self.document().findBlockByNumber(target.first)
        y = self.blockBoundingGeometry(block).translated(self.contentOffset()).top()
        if force or y < 0 or y > self.viewport().height() * .6:
            offset = self.viewport().height() // (3 * self.fontMetrics().lineSpacing())
            self.verticalScrollBar().setValue(max(0, block.firstLineNumber() - offset))

    def mark_review(self, items: dict) -> None:
        self._review_marks = []
        for cue in self.timeline.rows:
            item = items.get(cue.segment)
            if not item:
                continue
            mark = QTextEdit.ExtraSelection()
            mark.cursor = QTextCursor(self.document().findBlockByNumber(cue.first))
            mark.cursor.movePosition(QTextCursor.EndOfBlock, QTextCursor.KeepAnchor)
            conflict = item["type"] == "conflict"
            mark.format.setBackground(QColor("#ffe0db" if conflict else "#fff1c7"))
            mark.format.setForeground(QColor("#a22e20" if conflict else "#805812"))
            self._review_marks.append(mark)
        self.setExtraSelections(self._play_marks + self._review_marks)

    def selected_text(self) -> str:
        return self.textCursor().selectedText().replace(" ", "\n")  # Qt marks paragraph breaks with U+2029

    def selected_segments(self, row: int | None = None) -> list[str]:
        cursor = self.textCursor()
        first = self.document().findBlock(cursor.selectionStart()).blockNumber()
        last = self.document().findBlock(max(cursor.selectionStart(), cursor.selectionEnd() - 1)).blockNumber()
        if row is not None and not first <= row <= last:
            first = last = row
        return [cue.segment for cue in self.timeline.rows if cue.segment
                and cue.first <= last and cue.last >= first]

    def copy_selection(self) -> None:
        text = self.selected_text()
        if text and clipboard.set_text(text):
            self.copied.emit(len(text))

    def copy_all(self) -> None:
        text = self.toPlainText()
        if text and clipboard.set_text(text):
            self.copied.emit(len(text))

    def keyPressEvent(self, event) -> None:
        if event.matches(QKeySequence.Copy):
            self.copy_selection()
            return
        super().keyPressEvent(event)

    def contextMenuEvent(self, event) -> None:
        menu = self.createStandardContextMenu()
        row = self.cursorForPosition(event.pos()).blockNumber()
        segments = self.selected_segments(row)
        if segments:
            before = menu.actions()[0]
            action = menu.addAction("修正本段讲话人…" if len(segments) == 1 else f"修正所选 {len(segments)} 段讲话人…")
            action.triggered.connect(lambda: self.correct_speaker.emit(segments))
            menu.insertAction(before, action)
            menu.insertSeparator(before)
        for action in menu.actions():
            if action.objectName() == "edit-copy" or action.shortcut() == QKeySequence(QKeySequence.Copy):
                try:
                    action.triggered.disconnect()
                except (RuntimeError, TypeError):
                    pass
                action.triggered.connect(self.copy_selection)
        menu.addSeparator()
        menu.addAction("复制全部", self.copy_all)
        menu.exec(event.globalPos())

    def set_text_preserving(self, text: str, follow_end: bool = False) -> None:
        """Replace the text without losing the reader's place.

        While the user has a selection the update is skipped (it would wipe the selection);
        the next update after they click elsewhere catches up. With follow_end the view sticks
        to the bottom only if it was already there.
        """
        if text == self.toPlainText():
            return
        if self.textCursor().hasSelection():
            return
        bar = self.verticalScrollBar()
        at_end = bar.value() >= bar.maximum() - 4
        position = bar.value()
        self.setPlainText(text)
        bar.setValue(bar.maximum() if follow_end and at_end else min(position, bar.maximum()))


def app_icon(recording: bool = False) -> QIcon:
    pix = QPixmap(64, 64)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor("#14181b"))
    p.drawEllipse(2, 2, 60, 60)
    p.setBrush(RECORD if recording else ACCENT)
    if recording:
        p.drawRoundedRect(20, 20, 24, 24, 4, 4)
    else:
        p.drawEllipse(18, 18, 28, 28)
    p.end()
    return QIcon(pix)


def clock(seconds: float, hours: bool = False) -> str:
    s = int(seconds)
    if hours or s >= 3600:
        return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"
    return f"{s // 60:02d}:{s % 60:02d}"
