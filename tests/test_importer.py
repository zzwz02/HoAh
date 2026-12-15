import pytest
from PySide6.QtCore import QMimeData, QPointF, Qt, QTimer, QUrl
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QLineEdit

from hoah_lite import astra, audio, config, transcriber
from hoah_lite.controller import Controller
from hoah_lite.importer import import_recording
from hoah_lite.main_window import MainWindow
from hoah_lite.recorder import read_meta, read_title
from .conftest import tone
from .test_astra import AstraHttp, completed
from .test_transcriber import FakeHttp, ok


@pytest.fixture(autouse=True)
def local_data(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "data_dir", lambda: tmp_path / "app")
    monkeypatch.setattr(config, "get_api_key", lambda: (None, None))
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")


def test_import_stereo_file_and_transcribe_both_models(tmp_path, make_mp3):
    source = make_mp3("original.mp3", tone(2))
    recording = tmp_path / "会议 01.M4A"
    audio.run_ffmpeg(["-i", str(source), "-ar", "48000", "-ac", "2", str(recording)])
    before = recording.read_bytes()
    session = import_recording(recording)
    assert recording.read_bytes() == before
    meta = read_meta(session)
    assert meta["imported_file"] == recording.name
    assert meta["duration_sec"] == pytest.approx(2, abs=.2)
    assert meta["status"] == "recorded" and not read_title(session)
    recording.unlink()
    settings = config.Settings()
    legacy = transcriber.run_session(session, settings, "k", lambda _: None, http=FakeHttp([ok("普通转写")]))
    assert "普通转写" in legacy
    settings.transcription_model = config.ASTRA_MODEL
    http = AstraHttp([completed("[00:00:00 – 00:00:01] S01 system 讨论发布。\n录音标题：发布计划")])
    draft = astra.run_session(session, settings, "k", lambda _: None, http=http)
    assert "讨论发布" in draft and read_title(session) == "发布计划"
    assert (session / "transcript.md").read_text(encoding="utf8") == legacy


def test_reject_invalid_input_without_partial_session(tmp_path):
    broken = tmp_path / "损坏.wav"
    broken.write_bytes(b"not audio")
    for path in (broken, tmp_path / "missing.mp3", tmp_path / "file.txt"):
        with pytest.raises(ValueError):
            import_recording(path)
    assert broken.read_bytes() == b"not audio"
    assert not list(config.sessions_dir().iterdir())
    assert not list(config.data_dir().glob("import-*"))


def test_batch_import_picker_and_drag_drop(tmp_path, make_mp3):
    app = QApplication.instance() or QApplication([])
    controller = Controller(config.Settings(transcription_model=config.ASTRA_MODEL))
    win = MainWindow(controller)
    source = make_mp3("录音 01.mp3", tone(1))
    broken = tmp_path / "损坏.mp3"
    broken.write_bytes(b"not audio")
    win._import_dir = tmp_path

    def finish():
        controller.worker.join(timeout=15)
        assert not controller.is_busy
        app.processEvents()
        assert win.import_btn.isEnabled() and win.transcribe_btn.isEnabled()

    win.import_btn.click()
    picker = win._import_dialog
    assert picker.isVisible() and not picker.isModal() and win.isEnabled()
    assert picker.testOption(QFileDialog.DontUseNativeDialog)
    assert picker.fileMode() == QFileDialog.ExistingFiles
    win.import_btn.click()
    assert picker is win._import_dialog
    QTimer.singleShot(0, lambda: QTest.keyClick(picker, Qt.Key_Escape))
    app.processEvents()
    assert win._import_dialog is None and controller.worker is None

    win.import_btn.click()
    picker = win._import_dialog
    picker.findChild(QLineEdit, "fileNameEdit").setText(f'"{broken.name}" "{source.name}"')
    picker.accept()
    assert win._import_dialog is None
    assert not win.import_btn.isEnabled()
    finish()
    assert broken.name in win.error_banner.text()
    assert len(win.sessions) == 1 and source.stem in win.windowTitle()
    first = win.selected_session()
    assert win.playback.paths == {"system": first / "system.mp3"}
    assert win.playback.track.currentText() == "导入录音"
    assert win.playback.lengths["system"] == round(read_meta(first)["duration_sec"] * 1000)
    assert source.name in win.empty_detail.text()
    assert not (first / "astra").exists()

    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(source))])
    move = QDragEnterEvent(QPointF(10, 10), Qt.MoveAction, mime, Qt.LeftButton, Qt.NoModifier)
    win.dragEnterEvent(move)
    assert not move.isAccepted()
    args = (Qt.CopyAction | Qt.MoveAction, mime, Qt.LeftButton, Qt.NoModifier)
    enter = QDragEnterEvent(QPointF(10, 10), *args)
    win.dragEnterEvent(enter)
    assert enter.isAccepted()
    drop = QDropEvent(QPointF(10, 10), *args)
    win.dropEvent(drop)
    assert drop.isAccepted() and drop.dropAction() == Qt.CopyAction
    finish()
    assert not win.error_banner.text() and len(win.sessions) == 2
    assert first != win.selected_session() and first in win.sessions and source.is_file()
    win.deleteLater()
    app.processEvents()
