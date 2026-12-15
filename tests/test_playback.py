import threading
import time

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtGui import QTextCursor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QInputDialog, QLabel, QPushButton

from hoah_lite import astra, config, playback, speakers, transcriber
from hoah_lite.speaker_dialog import SegmentDialog
from hoah_lite.timeline import Timeline
from hoah_lite.widgets import TranscriptView
from .conftest import tone


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setattr(config, "data_dir", lambda: tmp_path)
    return QApplication.instance() or QApplication([])


def test_transcript_colors_preserve_text_and_segment_selection(app):
    view = TranscriptView()
    text = ("[00:00:00.000 – 00:00:04.000] S01【甲】 (0001) · 麦克风  \n发言一\n\n"
            "[00:00:04.000 – 00:00:06.000] S02【乙】 (0002) · 系统声音  \n发言二")
    view.setPlainText(text)
    view.highlighter.rehighlight()

    def speaker_color(line):
        block = view.document().findBlockByNumber(line)
        pos = block.text().index("【")
        return next(span.format.foreground().color() for span in block.layout().formats()
                    if span.start <= pos < span.start + span.length)

    assert speaker_color(0) != speaker_color(3)
    view.follow_time(4200, "both", True)
    view.selectAll()
    assert view.selected_text() == text
    assert view.selected_segments() == ["0001", "0002"]
    view.close()


def test_recorder_and_session_view_states(app, monkeypatch):
    from hoah_lite.controller import Controller
    from hoah_lite.main_window import MainWindow

    monkeypatch.setattr(config, "get_api_key", lambda: (None, None))
    controller = Controller(config.Settings(transcription_model=config.ASTRA_MODEL))
    win = MainWindow(controller)
    assert not win.copy_btn.isEnabled() and win.count_label.text() == "0"
    assert not win.rename_btn.isEnabled()
    controller.recording_changed.emit(True)
    controller.tick.emit(83, .5)
    assert win.timer_label.text() == "00:01:23" and win.meter.history[-1] == .5
    controller.recording_changed.emit(False)
    controller.tick.emit(0, 0)
    assert not win.meter.history and win.source_box.isEnabled()
    session = config.sessions_dir() / "20261215-092835"
    output = session / "astra"
    output.mkdir(parents=True)
    win.refresh_sessions()
    assert win.count_label.text() == "1" and win.selected_session() == session
    assert "2026-12-15" in win.session_list.item(0).text()
    assert not win.copy_btn.isEnabled()
    (output / "transcript.md").write_text("测试正文", encoding="utf8")
    win.refresh_sessions()
    assert win.pages.currentWidget() is win.text and win.copy_btn.isEnabled()
    win.view_buttons["polished"].click()
    assert win.pages.currentWidget() is not win.text and not win.copy_btn.isEnabled()
    win.view_buttons["raw"].click()
    assert win.text.toPlainText() == "测试正文"
    win.deleteLater()
    app.processEvents()


@pytest.fixture
def session_window(app, monkeypatch):
    from hoah_lite.controller import Controller
    from hoah_lite.main_window import MainWindow

    monkeypatch.setattr(config, "get_api_key", lambda: (None, None))
    output = config.sessions_dir() / "20261215-092835" / "astra"
    output.mkdir(parents=True)
    (output / "transcript.md").write_text("测试正文", encoding="utf8")
    win = MainWindow(Controller(config.Settings(transcription_model=config.ASTRA_MODEL)))
    yield win
    win.deleteLater()
    app.processEvents()


def test_session_title_survives_refresh_and_model_changes(session_window, monkeypatch):
    from hoah_lite.recorder import read_title, write_meta

    win = session_window
    session = win.selected_session()
    title = "发布 / 周会：计划"
    edits = iter([(f"  {title}  ", True), ("取消修改", False), ("  ", True)])
    initial = []

    def edit(dialog):
        initial.append(dialog.textValue())
        value, accepted = next(edits)
        dialog.setTextValue(value)
        return accepted

    monkeypatch.setattr(QInputDialog, "exec", edit)
    win.rename_btn.click()
    assert read_title(session) == title and title in win.windowTitle()
    assert win.text.toPlainText() == "测试正文"
    write_meta(session, {"duration_sec": 60})
    win.refresh_sessions()
    win.model_box.setCurrentIndex(0)
    assert win.model_box.currentData() != config.ASTRA_MODEL
    assert title in win.session_list.currentItem().text()
    assert "2026-12-15" in win.session_list.currentItem().text()
    win.rename_btn.click()
    assert read_title(session) == title
    win.session_list.itemDoubleClicked.emit(win.session_list.currentItem())
    assert initial == ["", title, title]
    assert read_title(session) == "" and title not in win.session_list.currentItem().text()
    assert win.selected_session() == session
    assert (session / "astra" / "transcript.md").read_text(encoding="utf8") == "测试正文"


@pytest.mark.parametrize("model", [config.ASTRA_MODEL, config.TRANSCRIBE_MODEL])
def test_redo_requires_explicit_confirmation(session_window, monkeypatch, model):
    from hoah_lite.main_window import RedoDialog
    from hoah_lite.recorder import write_title

    win = session_window
    session = win.selected_session()
    win.model_box.setCurrentIndex(win.model_box.findData(model))
    write_title(session, "周会")
    win.refresh_sessions()
    calls = []
    monkeypatch.setattr(win.c, "start_transcription", lambda path, redo=False: calls.append((path, redo)))
    execute = RedoDialog.exec
    dialogs = []

    def respond(box):
        text = " ".join(label.text() for label in box.findChildren(QLabel))
        cancel = next(b for b in box.findChildren(QPushButton) if b.isDefault())
        confirm = box.findChild(QPushButton, "redoConfirm")
        dialogs.append((text, cancel.text()))
        actions = [lambda: QTest.keyClick(box.focusWidget(), Qt.Key_Return),
                   lambda: QTest.keyClick(box.focusWidget(), Qt.Key_Escape),
                   box.close, cancel.click, confirm.click]
        QTimer.singleShot(0, actions[len(dialogs) - 1])
        return execute(box)

    monkeypatch.setattr(RedoDialog, "exec", respond)
    assert win.redo_btn.text() == "全部重新转写"
    for _ in range(4):
        win.redo_btn.click()
        assert not calls
    win.redo_btn.click()
    assert calls == [(session, True)] and len(dialogs) == 5
    for text, default in dialogs:
        assert "周会" in text and win.model_box.currentText() in text
        assert "将清除" in text and "润色稿" in text and "将保留" in text
        assert ("逐段修正" in text) == (model == config.ASTRA_MODEL)
        assert default == "取消"


def test_overlap_gaps_and_legacy():
    timeline = Timeline(
        "[00:00:00.100 – 00:00:04.000] S01【张】 (0001) · 麦克风  \n长发言\n\n"
        "[00:00:00.501 – 00:00:01.000] S02 (0002) · 系统声音  \n短发言\n\n"
        "[00:00:06.000 – 00:00:08.000] SOUND (0003) · 麦克风  \n[提示音]\n\n"
        "---\n\n[00:00:10] 附录")
    assert timeline.at_row(1).start == 100 and timeline.at_row(2) is None
    assert [c.segment for c in timeline.active(501, "both")] == ["0001", "0002"]
    assert [c.segment for c in timeline.active(1000, "both")] == ["0001"]
    assert not timeline.active(4000, "both") and timeline.near_gap(4000).start == 6000
    assert timeline.at_row(7).segment is None and len(timeline.rows) == 3
    traditional = Timeline("## 麦克风\n[00:00:00] 甲\n[01:03:01] 乙\n## 系统声音\n[00:00:00] 丙")
    assert len(traditional.active(1, "both")) == 2
    assert traditional.active(3781000, "microphone")[0].first == 2
    assert traditional.active(3781000, "system")[0].first == 4
    assert not Timeline("无时间戳的润色稿")


def test_real_ffmpeg_mix_and_seek(tmp_path, make_mp3):
    a = make_mp3("microphone.mp3", tone(1, 350))
    b = make_mp3("system.mp3", tone(2, 650))
    for start, expected in [(0, 32000), (1500, 8000)]:
        with playback.decode([a, b], start) as proc:
            signal = np.frombuffer(proc.stdout.read(), dtype="<f4")
            assert proc.wait() == 0
        assert abs(len(signal) - expected) < 50
        spectrum = abs(np.fft.rfft(signal[:8000]))
        assert spectrum[325] > 100 and (spectrum[175] > 100) == (start == 0)


def test_follow_and_controls(app, tmp_path, make_mp3, monkeypatch):
    make_mp3("system.mp3", tone(1))
    make_mp3("microphone.mp3", tone(1))
    runs = []

    def play(paths, start, stop, report):
        runs.append((paths, start, stop))
        report(start + 50)
        stop.wait(3)
        return start + 100

    monkeypatch.setattr(playback, "stream_audio", play)

    def wait_for(condition):
        deadline = time.monotonic() + 4
        while not condition() and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(.01)
        assert condition()

    view = TranscriptView()
    view.resize(420, 200)
    view.show()
    bar = playback.PlaybackBar(view)
    bar.resize(660, 40)
    bar.load(tmp_path)
    view.setPlainText("\n\n".join(
        f"[{astra.clock(i*10)} – {astra.clock((i+1)*10)}] S01 ({i+1:04d}) · 麦克风  \n发言{i}"
        for i in range(100)))
    wait_for(lambda: len(bar.lengths) == 2)
    assert bar.track.currentData() == "both"
    bar.play.click()
    wait_for(lambda: bar.position == 50)
    assert len(runs[0][0]) == 2
    bar.play.click()
    assert runs[0][2].is_set()
    bar.slider.setValue(890)
    app.processEvents()
    assert view.firstVisibleBlock().blockNumber() > 200 and len(view.extraSelections()) == 2
    pos = view.firstVisibleBlock().blockNumber()
    bar.follow.setChecked(False)
    bar.slider.setValue(100)
    assert view.firstVisibleBlock().blockNumber() == pos
    bar.follow.setChecked(True)
    assert view.firstVisibleBlock().blockNumber() < 40
    bar.track.setCurrentIndex(bar.track.findData("system"))
    bar.jump(200)
    wait_for(lambda: bar.position == 250)
    assert runs[-1][0] == [tmp_path / "system.mp3"]
    QTest.mouseClick(bar.slider, Qt.LeftButton, pos=QPoint(bar.slider.width() // 2, 6))
    wait_for(lambda: len(runs) == 3)
    assert abs(runs[-1][1] - bar.slider.maximum() / 2) < 20
    bar.load(None)
    assert runs[-1][2].is_set() and bar.position == 0 and bar.isHidden()
    bar._tick(runs[-1][2], 800)
    assert bar.position == 0
    view.close()


def test_speaker_edit_selected_segments(app, tmp_path):
    output = tmp_path / "astra"
    output.mkdir()
    part = astra.parse(
        "[00:00:01 – 00:00:04] S01 system 第一段\n"
        "[00:00:04 – 00:00:08] S01 system 第二段\n"
        "[00:00:08 – 00:00:12] S02 system 第三段\n"
        "[00:00:12 – 00:00:13] SOUND system [笑声]\n"
        "[00:00:13 – 00:00:14] UNKNOWN system 第五段",
        {"start": 0, "active": {"system": 14}}, 359)
    state = {"tracks": {"timeline": {"parts": [part]}}, "aliases": {"S01": "甲", "S02": "乙"},
             "samples": {"S01": [{"start": 1}, {"start": 4}]}}
    transcriber.save_state(output, state)
    raw = output / "transcript.md"
    polished = output / transcriber.POLISHED_MD
    raw.write_text(speakers.render(part["text"], state), encoding="utf8")
    polished.write_text(raw.read_text(encoding="utf8").replace("第一段", "人工校对"), encoding="utf8")
    view = TranscriptView()
    view.setPlainText(raw.read_text(encoding="utf8"))
    assert view.selected_segments(1) == ["0359"]
    assert view.selected_segments(10) == []
    cursor = view.textCursor()
    cursor.setPosition(view.document().findBlockByNumber(1).position())
    cursor.setPosition(view.document().findBlockByNumber(6).position(), QTextCursor.KeepAnchor)
    view.setTextCursor(cursor)
    assert view.selected_segments() == ["0359", "0360"]
    assert view.selected_segments(7) == ["0361"]
    dlg = SegmentDialog(output, ["0359"])
    dlg.target.setCurrentIndex(dlg.target.findData("S02"))
    dlg.save_btn.click()
    assert dlg.result() == 1
    updated = transcriber.load_state(output)
    assert updated["samples"]["S01"] == [{"start": 4}]
    assert updated["tracks"]["timeline"]["parts"][0]["text"] == part["text"]
    assert len(speakers._sample_options(updated)["S01"]) == 1
    speakers.assign(output, "S02", "乙改名")
    for path in (raw, polished):
        text = path.read_text(encoding="utf8")
        assert "S02【乙改名】 (0359)" in text and "S01【甲】 (0360)" in text
    assert "人工校对" in polished.read_text(encoding="utf8")
    speakers.correct_segments(output, ["0359", "0360"], "UNKNOWN")
    assert "UNKNOWN (0359)" in raw.read_text(encoding="utf8")
    speakers.correct_segments(output, ["0359", "0363"], None, name="丙")
    assert raw.read_text(encoding="utf8").count("S03【丙】") == 2
    speakers.correct_segments(output, ["0359", "0360", "0363"], None)
    restored = raw.read_text(encoding="utf8")
    assert "S01【甲】 (0359)" in restored and "UNKNOWN (0363)" in restored
    with pytest.raises(ValueError):
        speakers.correct_segments(output, ["0362"], "S01")
    assert not speakers.library()
