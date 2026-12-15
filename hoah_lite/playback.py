"""Local MP3 playback with a shared sample clock for both capture tracks."""

from __future__ import annotations

import ctypes
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import soundcard as sc
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QHBoxLayout, QLabel, QPushButton, QSlider, QStyle, QWidget,
)

from . import audio, config
from .recorder import read_meta
from .theme import icon
from .widgets import clock

RATE = audio.SAMPLE_RATE


def decode(paths: list[Path], start_ms: int) -> subprocess.Popen:
    args = [audio.FFMPEG, "-nostdin", "-loglevel", "error"]
    for path in paths:
        args += ["-ss", f"{start_ms / 1000:.3f}", "-i", str(path)]
    if len(paths) == 2:
        args += ["-filter_complex", "amix=inputs=2:duration=longest:dropout_transition=0"]
    args += ["-vn", "-ar", str(RATE), "-ac", "1", "-f", "f32le", "pipe:1"]
    return subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def stream_audio(paths: list[Path], start_ms: int, stop: threading.Event, report) -> int:
    """Bound memory even on long meetings. Count played samples, excluding device buffering."""
    with decode(paths, start_ms) as process:
        try:
            frames = 0
            with sc.default_speaker().player(RATE, blocksize=RATE // 25) as player:
                while not stop.is_set():
                    raw = process.stdout.read(RATE // 10 * 4)
                    if not raw or stop.is_set():
                        break
                    data = np.frombuffer(raw, dtype="<f4")
                    player.play(data)
                    frames += len(data)
                    pending = getattr(player, "currentpadding", 0)
                    report(start_ms + max(0, frames - pending) * 1000 // RATE)
                if not stop.is_set():
                    stop.wait(getattr(player, "currentpadding", 0) / RATE)
            if not stop.is_set() and process.wait() != 0:
                raise audio.AudioError("无法解码录音，请检查 MP3 文件。")
            return start_ms + frames * 1000 // RATE
        finally:
            if process.poll() is None:
                process.kill()


class SeekSlider(QSlider):
    """Click anywhere on the timeline or drag, committing just one seek on release."""

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.setSliderDown(True)
            self._move(event)
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.isSliderDown():
            self._move(event)
        else:
            super().mouseMoveEvent(event)

    def _move(self, event):
        handle = self.style().pixelMetric(QStyle.PM_SliderLength, None, self)
        position = round(event.position().x() - handle / 2)
        self.setSliderPosition(QStyle.sliderValueFromPosition(
            0, self.maximum(), position, max(1, self.width() - handle)))

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.isSliderDown():
            self._move(event)
            self.setSliderDown(False)
        else:
            super().mouseReleaseEvent(event)


class PlaybackBar(QWidget):
    error = Signal(str)
    _progress = Signal(object, int)
    _finished = Signal(object, int, str)
    _durations = Signal(object, object)

    def __init__(self, transcript):
        super().__init__()
        self.transcript = transcript
        self.session = None
        self.paths = {}
        self.lengths = {}
        self.position = 0
        self._run = None
        self._resume = False
        self._probe = None
        self._disposed = threading.Event()
        self.destroyed.connect(self._disposed.set)
        self._output_lock = threading.Lock()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(10)
        self.play_icon = icon("play", "white")
        self.pause_icon = icon("pause", "white")
        self.play = QPushButton(self.play_icon, "播放")
        self.play.setObjectName("primary")
        self.play.clicked.connect(self.toggle)
        self.slider = SeekSlider(Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.setMinimumWidth(90)
        self.slider.setSingleStep(1000)
        self.slider.setPageStep(10000)
        self.slider.setAccessibleName("回放进度")
        self.slider.setToolTip("点击或拖动定位，左右方向键微调 1 秒")
        self.slider.setStyleSheet("""
            QSlider::groove:horizontal { background: #dfe8eb; border-radius: 3px; height: 6px; }
            QSlider::sub-page:horizontal { background: #11998f; border-radius: 3px; }
            QSlider::handle:horizontal { background: #087e78; width: 14px; margin: -4px 0; border-radius: 7px; }
        """)
        self.slider.sliderPressed.connect(self._begin_drag)
        self.slider.sliderReleased.connect(self._end_drag)
        self.slider.valueChanged.connect(self._seek)
        self.time = QLabel()
        self.time.setStyleSheet("font-family: Consolas;")
        self.track = QComboBox()
        self.track.setToolTip("选择回放音轨")
        self.track.currentIndexChanged.connect(self._switch_track)
        self.follow = QCheckBox("跟随逐字稿")
        self.follow.setChecked(True)
        self.follow.toggled.connect(lambda _: self.sync(force=True))
        self.follow.setToolTip("按已有时间戳滚动，双击带时间戳的语段可从该处播放")
        for widget in (self.play, self.time, self.slider, self.track, self.follow):
            layout.addWidget(widget, int(widget is self.slider))
        self.transcript.jump.connect(self.jump)
        self.transcript.timeline_changed.connect(self._timeline_changed)
        self._progress.connect(self._tick)
        self._finished.connect(self._done)
        self._durations.connect(self._set_lengths)
        self.hide()

    def load(self, session: Path | None):
        paths = {t: session / f"{t}.mp3" for t in config.TRACK_LABELS
                 if session and (session / f"{t}.mp3").is_file()}
        if session == self.session and self.paths == paths:
            return
        self.pause()
        self._resume = False
        self.session, self.paths = session, paths
        self.lengths = {}
        self._probe = token = object()
        self.setVisible(bool(paths))
        self.track.blockSignals(True)
        self.track.clear()
        if len(paths) == 2:
            self.track.addItem("双轨混音", "both")
        meta = read_meta(session) if paths else {}
        for name in paths:
            self.track.addItem("导入录音" if meta.get("imported_file") else config.TRACK_LABELS[name], name)
        self.track.blockSignals(False)
        self.track.setEnabled(len(paths) > 1)
        self.slider.setMaximum(round((meta.get("duration_sec") or 0) * 1000))
        self._show_position(0)
        if not paths:
            return

        # Imports already store the measured duration of the converted MP3.
        if meta.get("imported_file") and len(paths) == 1 and self.slider.maximum():
            self.lengths = {self.track.currentData(): self.slider.maximum()}
            return

        def probe():
            lengths = {}
            for name, path in paths.items():
                if token is not self._probe or self._disposed.is_set():
                    return
                try:
                    lengths[name] = round(audio.duration(path) * 1000)
                except (OSError, audio.AudioError):
                    pass
            if token is self._probe and not self._disposed.is_set():
                self._durations.emit(token, lengths)

        threading.Thread(target=probe, daemon=True).start()

    def _set_lengths(self, token, lengths):
        if token is self._probe:
            self.lengths = lengths
            self._update_range()

    def _update_range(self):
        length = self.lengths.get(self.track.currentData(), max(self.lengths.values(), default=0))
        if length:
            self.slider.blockSignals(True)
            self.slider.setMaximum(length)
            self.slider.blockSignals(False)
        self._show_position(min(self.position, self.slider.maximum()))

    def _switch_track(self):
        playing = self._run is not None
        self.pause()
        self._update_range()
        self.sync(force=True)
        if playing and (not self.slider.maximum() or self.position < self.slider.maximum()):
            self.toggle()

    def _timeline_changed(self):
        self.follow.setEnabled(bool(self.transcript.timeline))
        self.sync(force=True)

    def sync(self, force=False):
        self.transcript.follow_time(self.position if self.paths else -1, self.track.currentData(),
                                    self.follow.isChecked(), force)

    def _show_position(self, ms):
        self.position = ms
        self.slider.blockSignals(True)
        if ms > self.slider.maximum():
            self.slider.setMaximum(ms)
        self.slider.setValue(ms)
        self.slider.blockSignals(False)
        hours = self.slider.maximum() >= 3600000
        self.time.setText(f"{clock(ms / 1000, hours)} / {clock(self.slider.maximum() / 1000, hours)}")
        self.sync()

    def _begin_drag(self):
        self._resume = self._run is not None
        self.pause()

    def _end_drag(self):
        if self._resume and self.position < self.slider.maximum():
            self._resume = False
            self.toggle()

    def _seek(self, ms):
        restart = self._run is not None
        self.pause()
        self._show_position(ms)
        if restart and ms < self.slider.maximum():
            self.toggle()

    def jump(self, ms):
        if self.paths and self.isEnabled():
            self.pause()
            self._show_position(ms)
            self.toggle()

    def pause(self):
        if self._run is not None:
            self._run.set()
            self._run = None
        self.play.setIcon(self.play_icon)
        self.play.setText("播放")

    def toggle(self):
        if self._run is not None:
            self.pause()
            return
        if not self.paths or not self.isEnabled():
            return
        if self.position >= self.slider.maximum():
            self._show_position(0)
        self.sync(force=True)
        self.play.setIcon(self.pause_icon)
        self.play.setText("暂停")
        self._run = stop = threading.Event()
        track = self.track.currentData()
        paths = list(self.paths.values()) if track == "both" else [self.paths[track]]
        start = self.position

        def work():
            initialized = sys.platform == "win32" and ctypes.windll.ole32.CoInitializeEx(None, 0) >= 0
            end, error = start, ""
            try:
                with self._output_lock:
                    if not stop.is_set():
                        end = stream_audio(paths, start, stop, lambda ms: self._progress.emit(stop, ms))
            except Exception as exc:
                error = f"无法回放录音，请检查音频文件和默认输出设备。{exc}"
            finally:
                if initialized:
                    ctypes.windll.ole32.CoUninitialize()
            if not stop.is_set():
                self._finished.emit(stop, end, error)

        threading.Thread(target=work, name="playback", daemon=True).start()

    def _tick(self, stop, ms):
        if stop is self._run:
            self._show_position(ms)

    def _done(self, stop, end, error):
        if stop is not self._run:
            return
        self.pause()
        if error:
            self.error.emit(error)
        else:
            self._show_position(self.slider.maximum() or end)
