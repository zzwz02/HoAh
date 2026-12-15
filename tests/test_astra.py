import base64
import json

import pytest

from hoah_lite import astra, config, polisher, transcriber
from hoah_lite.config import ASTRA_MODEL, Settings, result_dir
from hoah_lite.recorder import read_title, write_meta, write_title
from hoah_lite.transcriber import TranscribeError

from .conftest import silence, tone
from .test_transcriber import FakeHttp, FakeResponse, ok


@pytest.fixture(autouse=True)
def isolate_voice_library(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "data_dir", lambda: tmp_path)


def completed(text):
    return FakeResponse(events=[
        {"type": "response.output_text.delta", "delta": text},
        {"type": "response.output_text.done", "text": text},
        {"type": "response.completed", "response": {"status": "completed", "output": [
            {"type": "message", "content": [{"type": "output_text", "text": text}]}
        ]}},
    ])


class AstraHttp(FakeHttp):
    def post(self, url, **kwargs):
        assert url == "https://api.openai.com/v1/responses"
        return super().post(url, **kwargs)


def test_settings_upgrade(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "data_dir", lambda: tmp_path)
    for old in ({"languages": "ja"}, {"languages": "ja", "transcription_model": "obsolete"}):
        (tmp_path / "settings.json").write_text(json.dumps(old))
        s = Settings.load()
        assert s.transcription_model == "gpt-transcribe" and s.languages == "ja"
    s.transcription_model = ASTRA_MODEL
    s.save()
    assert Settings.load() == s


def test_pair_and_model_isolation(tmp_path, make_mp3):
    make_mp3("microphone.mp3", tone(5))
    make_mp3("system.mp3", tone(3, 440))
    settings = Settings(transcription_model=ASTRA_MODEL, vocabulary="MACA\n<HPC>\nmaca", context="算法讨论")
    old = transcriber.run_session(tmp_path, Settings(), "k", lambda e: None, http=FakeHttp([ok("甲"), ok("乙")]))
    http = AstraHttp([completed("[00:00:00.180 – 00:00:02.100] S01 both 测试一下。\n"
                                "[00:00:01.000 – 00:00:02.000] UNKNOWN system [重叠][听不清]\n"
                                "[00:00:03.500 – 00:00:04.000] SOUND microphone [笑声]\n录音标题：测试录音")])
    events = []
    md = astra.run_session(tmp_path, settings, "k", events.append, http=http)
    assert len(http.calls) == 1
    assert read_title(tmp_path) == "测试录音"
    assert "录音标题" not in md and all("录音标题" not in e["text"] for e in events if e["type"] == "delta")
    call = http.calls[0]
    assert call["headers"]["Authorization"] == "Bearer k" and call["stream"]
    body = call["json"]
    assert body["model"] == ASTRA_MODEL and not body["store"]
    content = body["input"][0]["content"]
    clips = [p["audio_url"] for p in content if p["type"] == "input_audio"]
    assert len(clips) == 2 and clips[0] != clips[1]
    for clip in clips:
        assert clip.startswith("data:audio/mpeg;base64,")
        assert len(base64.b64decode(clip.split(",")[1])) > 1000
    context = content[0]["text"]
    assert "zh-cn, en" in context and "MACA、HPC" in context and "算法讨论" in context
    assert "S01 (0001) · 双轨" in md and md.count("测试一下") == 1
    assert "UNKNOWN (0002)" in md and "[重叠][听不清]" in md and "SOUND (0003)" in md
    assert any(e["type"] == "delta" and "测试一下" in e["text"] for e in events)
    output = result_dir(tmp_path, ASTRA_MODEL)
    assert (output / "transcript.md").read_text(encoding="utf8") == md
    assert (tmp_path / "transcript.md").read_text(encoding="utf8") == old
    assert astra.run_session(tmp_path, settings, "k", events.append, http=AstraHttp([])) == md
    transcriber.reset_state(output)
    assert transcriber.run_session(tmp_path, Settings(), "k", events.append, http=FakeHttp([])) == old


def test_joint_windows_resume_with_voice_and_global_time(tmp_path, make_mp3, monkeypatch):
    monkeypatch.setattr(astra, "WINDOW_SEC", 6)
    make_mp3("microphone.mp3", tone(9))
    make_mp3("system.mp3", silence(4))
    settings = Settings(transcription_model=ASTRA_MODEL)
    output = result_dir(tmp_path, ASTRA_MODEL)
    http = AstraHttp([completed("[00:00:00.100 – 00:00:04.100] S01 microphone 第一部分"),
                      FakeResponse(events=[{"type": "response.output_text.delta", "delta": "残缺"},
                                           {"type": "response.incomplete",
                                            "response": {"incomplete_details": {"reason": "max_output_tokens"}}}])])
    with pytest.raises(TranscribeError, match="max_output_tokens"):
        astra.run_session(tmp_path, settings, "k", lambda e: None, http=http)
    assert len(http.calls) == 2
    assert "录音标题" not in http.calls[0]["json"]["instructions"]
    assert not read_title(tmp_path)
    parts = transcriber.load_state(output)["tracks"]["timeline"]["parts"]
    assert parts[0]["end"] == parts[1]["start"] <= 6
    assert [p["status"] for p in parts] == ["done", "error"]
    assert "system" not in parts[0]["active"] and parts[1]["text"] == ""
    http = AstraHttp([completed("[00:00:00.000 – 00:00:01.000] S01 microphone 第二部分\n录音标题：版本发布计划讨论")])
    md = astra.run_session(tmp_path, settings, "k", lambda e: None, http=http)
    assert len(http.calls) == 1
    content = http.calls[0]["json"]["input"][0]["content"]
    assert "第一部分" in content[0]["text"] and "参考声音 S01" in content[1]["text"]
    assert "前文摘录" in content[0]["text"] and "录音标题" in http.calls[0]["json"]["instructions"]
    assert read_title(tmp_path) == "版本发布计划" and "录音标题" not in md
    assert md.count("第一部分") == md.count("第二部分") == 1 and "S01 (0002)" in md
    assert "[" + astra.clock(round(parts[1]["start"] * 1000)) in md


@pytest.mark.parametrize("during", [False, True])
def test_auto_title_respects_manual_edits(tmp_path, make_mp3, during):
    make_mp3("system.mp3", tone(1))
    manual = "我自己的录音标题"
    if not during:
        write_title(tmp_path, manual)

    def edit(event):
        if during and event["type"] == "delta":
            write_title(tmp_path, manual)

    http = AstraHttp([completed("[00:00:00 – 00:00:01] S01 system 讨论版本计划。\n录音标题：版本计划")])
    astra.run_session(tmp_path, Settings(transcription_model=ASTRA_MODEL), "k", edit, http=http)
    assert ("录音标题" in http.calls[0]["json"]["instructions"]) == during
    assert read_title(tmp_path) == manual


def test_silent_pair(tmp_path, make_mp3):
    make_mp3("system.mp3", silence(2))
    make_mp3("microphone.mp3", silence(1))
    md = astra.run_session(tmp_path, Settings(transcription_model=ASTRA_MODEL),
                                 "k", lambda e: None, http=AstraHttp([]))
    assert "静音，未转写" in md and not read_title(tmp_path)


@pytest.mark.parametrize("text", ["", "总结", "[00:00:01 – 00:00:01] S01 system 错误",
                                  "[00:00:01 – 00:00:03] S01 system 越界",
                                  "[00:00:00 – 00:00:01] S01 both 错轨"])
def test_invalid_output_never_cached(text):
    with pytest.raises(ValueError):
        astra.parse(text, {"start": 0, "active": {"system": 2}}, 1)


def test_dropped_stream_retries_instead_of_using_partial():
    lost = FakeResponse(events=[{"type": "response.output_text.delta", "delta": "残缺"}])
    responses = iter([lost, completed("完整")])
    assert astra.transcribe_audio({}, "k", lambda _: None, http=AstraHttp(responses), sleep=lambda _: None) == "完整"


def test_astra_polish_preserves_headers(tmp_path, make_mp3, monkeypatch):
    make_mp3("system.mp3", tone(5))
    settings = Settings(transcription_model=ASTRA_MODEL)
    text = "\n".join(f"[00:00:0{i}.000 – 00:00:0{i}.900] S0{i+1} system " + "测试措字。" * 130 for i in range(4))
    raw = astra.run_session(tmp_path, settings, "k", lambda e: None, http=AstraHttp([completed(text)]))

    def polish(key, instructions, user, schema, name, **kwargs):
        if name == "glossary":
            return {"terms": []}, {}
        lines = user.split("本块原文：\n")[1].splitlines()
        assert all(line.startswith("(") for line in lines)
        return {"paragraphs": [line.replace("措字", "错字") for line in lines],
                "corrections": [], "uncertain": []}, {}

    monkeypatch.setattr(polisher, "call_luna", polish)
    md = astra.polish_only(tmp_path, settings, "k", lambda e: None)
    assert "错字" in md and "措字" not in md
    assert [l for l in md.splitlines() if l.startswith("[")] == [l for l in raw.splitlines() if l.startswith("[")]
    assert not (tmp_path / transcriber.POLISHED_MD).exists()


def test_controller_routes_to_original_or_astra_without_touching_legacy_files(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from hoah_lite.controller import Controller

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(config, "data_dir", lambda: tmp_path)
    monkeypatch.setattr(config, "get_api_key", lambda: ("k", "test"))
    session = config.sessions_dir() / "20261214-000000"
    session.mkdir()
    write_meta(session, {"status": "recorded"})
    controller = Controller(Settings())
    calls = []

    def run_legacy(directory, settings, key, emit):
        calls.append(("legacy", directory, settings.transcription_model))
        (directory / "transcript.md").write_text("original", encoding="utf8")
        return "original"

    def fail_astra(directory, settings, key, emit):
        calls.append(("astra", directory, settings.transcription_model))
        raise TranscribeError("Astra unavailable")

    monkeypatch.setattr(transcriber, "run_session", run_legacy)
    monkeypatch.setattr(astra, "run_session", fail_astra)
    controller.start_transcription(session)
    controller.worker.join(timeout=5)
    app.processEvents()
    assert calls == [("legacy", session, "gpt-transcribe")]
    assert not (session / "astra").exists()
    originals = {file: file.read_bytes() for file in session.iterdir()}

    controller.settings.transcription_model = ASTRA_MODEL
    controller.save_settings()
    controller.start_transcription(session, redo=True)
    controller.worker.join(timeout=5)
    app.processEvents()
    assert calls[1:] == [("astra", session, ASTRA_MODEL)]
    assert controller.last_error == "Astra unavailable"
    assert all(path.read_bytes() == before for path, before in originals.items())


def test_main_window_switches_saved_drafts(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from hoah_lite.controller import Controller
    from hoah_lite.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(config, "data_dir", lambda: tmp_path)
    monkeypatch.setattr(config, "get_api_key", lambda: (None, None))
    session = config.sessions_dir() / "20261214-000000"
    (session / "astra").mkdir(parents=True)
    write_meta(session, {"status": "transcribed"})
    (session / "transcript.md").write_text("原稿", encoding="utf8")
    (session / "astra/transcript.md").write_text("带说话人的原稿", encoding="utf8")
    window = MainWindow(Controller(Settings()))
    assert window.text.toPlainText() == "原稿"
    window.model_box.setCurrentIndex(1)
    assert window.text.toPlainText() == "带说话人的原稿"
    assert Settings.load().transcription_model == ASTRA_MODEL
    window._set_busy(True)
    assert not window.model_box.isEnabled()
    window._set_busy(False)
    window.model_box.setCurrentIndex(0)
    assert window.text.toPlainText() == "原稿"
    window.deleteLater()
    app.processEvents()
