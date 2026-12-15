import base64
import json
import wave

import numpy as np
import pytest

from hoah_lite import astra, config, speakers, transcriber, voice_index
from .conftest import tone
from .test_astra import AstraHttp, completed


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "data_dir", lambda: tmp_path)


def record(tmp_path, make_mp3, folder, response):
    session = tmp_path / folder
    session.mkdir()
    make_mp3(f"{folder}/system.mp3", tone(10))
    http = AstraHttp([completed(response)])
    settings = config.Settings(transcription_model=config.ASTRA_MODEL)
    md = astra.run_session(session, settings, "k", lambda _: None, http=http)
    return session / "astra", md, http.calls[0]["json"]


def test_extract_confirm_reuse_and_correct(tmp_path, make_mp3, monkeypatch):
    class Model:
        version = "test"
        warning = ""

        def encode(self, path):
            return np.array([0., 1.] if path.name.startswith("S01-") else [1., 0.], dtype=np.float32)
    monkeypatch.setattr(voice_index, "Encoder", Model)

    output, raw, _ = record(tmp_path, make_mp3, "one",
        "[00:00:00.000 – 00:00:03.000] S01 system 没有选中\n"
        "[00:00:04.000 – 00:00:09.500] S01* system S01 在原话里不应改名")
    state = transcriber.load_state(output)
    assert not speakers.library()
    assert len(state["samples"]["S01"]) == 1
    clip = state["samples"]["S01"][0]
    assert clip["start"] == 4
    wav = speakers.sample_path(output, clip)
    with wave.open(str(wav)) as f:
        assert f.getframerate() == 16000 and f.getnchannels() == 1
        assert f.getnframes() == 80000
    polished = output / transcriber.POLISHED_MD
    polished.write_text(raw, encoding="utf8")
    speakers.assign(output, "S01", "仅本场")
    assert not speakers.library()
    speakers.enroll("工程师甲", wav)
    speakers.assign(output, "S01", "工程师甲")
    for path in (output / "transcript.md", polished):
        md = path.read_text(encoding="utf8")
        assert md.count("S01【工程师甲】") == 2 and "仅本场" not in md
        assert "S01 在原话里不应改名" in md
    assert "工程师甲" not in transcriber.load_state(output)["tracks"]["timeline"]["parts"][0]["text"]

    second, md, body = record(tmp_path, make_mp3, "two",
        "[00:00:00 – 00:00:04] S05* system 新会议\n"
        "[00:00:05 – 00:00:09] S01 system 另一个人")
    content = body["input"][0]["content"]
    assert "工程师甲" not in json.dumps(body, ensure_ascii=False)
    assert len(content) == 3 and "V01" not in json.dumps(content)
    assert content[-1]["audio_url"].startswith("data:audio/mpeg")
    http = AstraHttp([completed("V01")])
    assert astra.review_match(second, "S05", "k", http=http) == "工程师甲"
    review = http.calls[0]["json"]
    assert "工程师甲" not in json.dumps(review, ensure_ascii=False)
    assert base64.b64decode(review["input"][0]["content"][-1]["audio_url"].split(",")[1]) == wav.read_bytes()
    assert "S05【工程师甲·自动】 (0001)" in md and "S01 (0002)" in md
    assert "@" not in md
    speakers.assign(second, "S05", "")
    assert "工程师甲" not in (second / "transcript.md").read_text(encoding="utf8")
    speakers.assign(second, "S05", "乙")
    assert "S05【乙】" in (second / "transcript.md").read_text(encoding="utf8")

    key = next(iter(speakers.library()))
    profile = speakers.profile_path(speakers.library()[key]["samples"][0]["key"])
    speakers.enable(key, False)
    assert not speakers.index().vectors
    speakers.enable(key, True)
    assert speakers.library()
    speakers.remove(key)
    assert not profile.exists() and not speakers.library()
    assert wav.is_file() and "工程师甲" in polished.read_text(encoding="utf8")


def test_conflicts_and_bad_samples_are_not_reused():
    part = {"start": 0, "active": {"system": 100}}
    refs = {"V01": {"id": "p", "name": "甲"}, "V02": {"id": "q", "name": "乙"}}
    parsed = astra.parse(
        "[00:00:00 – 00:00:06] S01@V01* system 会重叠\n"
        "[00:00:05 – 00:00:09] S02@V02* system 也是重叠\n"
        "[00:00:10 – 00:00:14] S03@V01* system [听不清]\n"
        "[00:00:15 – 00:00:19] C01 system 不稳定\n"
        "[00:00:20 – 00:00:21] S04@V01 system 短语\n"
        "[00:00:24 – 00:00:29] UNKNOWN system 不知道\n"
        "[00:00:30 – 00:00:35] SOUND system [音乐]", part, 1, refs)
    assert not parsed["samples"] and not parsed["matches"]
    a = astra.parse("[00:00:00 – 00:00:04] S01@V01 system A", part, 1, refs)
    b = astra.parse("[00:00:00 – 00:00:04] S02@V01 system B", part, 2, refs)
    c = astra.parse("[00:00:00 – 00:00:04] S01@V02 system C", part, 3, refs)
    assert not speakers.matches([a, b]) and not speakers.matches([a, c])
    assert speakers.matches([a, a])["S01"]["name"] == "甲"
    assert not astra.parse("[00:00:00 – 00:00:04] S01@V03 system D", part, 4, refs)["matches"]


def test_unlimited_profiles_multiple_samples_and_cache(tmp_path):
    class Model:
        version = "test"
        calls = 0

        def encode(self, path):
            self.calls += 1
            return np.eye(14, dtype=np.float32)[int(path.read_text())]

    path = tmp_path / "sample.wav"
    for i in range(12):
        path.write_text(str(i))
        key = speakers.enroll(f"p{i}", path)
    speakers.enable(key, False)
    speakers.enable(key, True)
    assert len(speakers.library()) == 12
    model = Model()
    lookup = voice_index.Index(speakers.library(), speakers.profile_path, model)
    assert len(lookup.vectors) == 12 and model.calls == 12
    result = lookup.query([path])
    assert result["status"] == "auto" and result["top"][0]["name"] == "p11" and len(result["top"]) == 3
    speakers.enroll("p11", path)
    path.write_text("12")
    assert speakers.enroll("p11", path) == key
    assert len(speakers.library()[key]["samples"]) == 2
    lookup = voice_index.Index(speakers.library(), speakers.profile_path, model)
    assert model.calls == 14  # 12 enrolled, one query, one newly enrolled
    speakers.remove(key, speakers.library()[key]["samples"][1]["key"])
    assert len(speakers.library()[key]["samples"]) == 1


def test_reference_audio_budget_instead_of_headcount(monkeypatch):
    monkeypatch.setattr(astra, "_clip", lambda *a, **kw: {"type": "input_audio"})
    voices = {f"S{i:02d}": ["system", 0, 5] for i in range(1, 50)}
    body = astra.request_body({"system": None, "microphone": None},
                              {"system": 480, "microphone": 480},
                              {"start": 0, "active": {"system": 480, "microphone": 480}},
                              [{"voices": voices}], [], [], "")
    clips = sum(p["type"] == "input_audio" for p in body["input"][0]["content"])
    assert 6 < clips - 2 < len(voices)
    assert (960.4 + (clips - 2) * 5.2) * astra.BYTES_PER_SECOND <= astra.DECODED_BUDGET


def test_legacy_single_sample_migration(tmp_path):
    key = "a" * 32
    root = tmp_path / "speakers"
    root.mkdir()
    (root / "index.json").write_text(json.dumps({key: {"name": "旧记录", "enabled": True}}))
    (root / f"{key}.wav").write_bytes(b"old")
    path = tmp_path / "new.wav"
    path.write_bytes(b"new")
    assert speakers.enroll("旧记录", path) == key
    samples = speakers.library()[key]["samples"]
    assert len(samples) == 2
    assert [speakers.profile_path(c["key"]).read_bytes() for c in samples] == [b"old", b"new"]


def write_wav(path, frequency):
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(tone(3, freq=frequency).tobytes())
    return path


def test_local_eres2netv2_if_installed(tmp_path):
    if not voice_index.model_path().is_file():
        pytest.skip("Local ERes2NetV2 weights unavailable")
    model = voice_index.Encoder()
    assert model.net is not None, model.warning
    wav = write_wav(tmp_path / "input.wav", 277)
    vector = model.encode(wav)
    assert vector.shape == (192,)
    assert np.dot(vector, model.encode(wav)) == pytest.approx(1, abs=1e-5)


def test_correction_preserves_other_samples_and_manual_edits(tmp_path, make_mp3, monkeypatch):
    class Model:
        version = "test"
        warning = ""

        def encode(self, path):
            return np.array([1., 0.], dtype=np.float32)

    monkeypatch.setattr(voice_index, "Encoder", Model)
    old = speakers.enroll("甲", write_wav(tmp_path / "initial.wav", 330))
    output, md, _ = record(tmp_path, make_mp3, "feedback",
        "[00:00:00 – 00:00:04] S01* system 旧正文\n"
        "[00:00:05 – 00:00:09] S02* system 另一段")
    path = output / "transcript.md"
    path.write_text(md.replace("旧正文", "人工校对"), encoding="utf8")
    state = transcriber.load_state(output)
    clips = state["samples"]["S01"]
    assert speakers.confirmable(state)["S01"] == "甲"
    speakers.enable(old, False)
    assert not speakers.confirmable(state)
    speakers.enable(old, True)
    speakers.confirm(output, "S01", "甲", clips)
    assert len(speakers.library()[old]["samples"]) == 2
    assert voice_index.stats() == (1, 1, 1)
    speakers.confirm(output, "S01", "乙", clips)
    new = transcriber.load_state(output)["confirmed"]["S01"]
    assert len(speakers.library()[old]["samples"]) == len(speakers.library()[new]["samples"]) == 1
    assert voice_index.stats() == (1, 0, 0)
    result = speakers.index().query([speakers.sample_path(output, clips[0])])
    assert result["confusion"] and result["status"] == "review"
    for key in (old, new):
        speakers.enable(key, False)
    assert speakers.refresh(output, speakers.index())
    assert not transcriber.load_state(output)["recognition"]
    text = path.read_text(encoding="utf8")
    assert "人工校对" in text and "S01【乙】" in text and "·自动" not in text
    damaged = speakers.sample_path(output, clips[0])
    damaged.write_bytes(b"bad")
    with pytest.raises(ValueError):
        speakers.confirm(output, "S01", "丙", clips)
    assert len(speakers.library()) == 2


def test_offline_fallback_only_recommends(tmp_path, monkeypatch):
    monkeypatch.setattr(voice_index, "model_path", lambda: tmp_path / "missing.onnx")
    wav = write_wav(tmp_path / "sample.wav", 233)
    speakers.enroll("甲", wav)
    result = speakers.index().query([wav])
    assert result["top"][0]["score"] == pytest.approx(1)
    assert result["status"] == "review"


def test_old_session_extracts_without_request_and_respects_time_limits(tmp_path, make_mp3):
    from hoah_lite.recorder import CHUNK_SECONDS

    assert CHUNK_SECONDS == 300 and astra.WINDOW_SEC == 480
    output, _, _ = record(tmp_path, make_mp3, "old", "[00:00:00 – 00:00:04] S01 system 旧版")
    state = transcriber.load_state(output)
    speakers.sample_path(output, state["samples"]["S01"][0]).unlink()
    del state["samples"]
    part = state["tracks"]["timeline"]["parts"][0]
    del part["samples"], part["matches"]
    transcriber.save_state(output, state)
    astra.run_session(output.parent, config.Settings(transcription_model=config.ASTRA_MODEL),
                      "k", lambda _: None, http=AstraHttp([]))
    updated = transcriber.load_state(output)
    assert speakers.sample_path(output, updated["samples"]["S01"][0]).is_file()


def test_dialog_restores_legacy_samples_locally(tmp_path, make_mp3, monkeypatch):
    import time
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from hoah_lite.speaker_dialog import SpeakerDialog

    app = QApplication.instance() or QApplication([])
    output, _, _ = record(tmp_path, make_mp3, "legacy",
        "[00:00:00 – 00:00:04] S01 system 发言\n"
        "[00:00:05 – 00:00:09] S02 system 回答")
    speakers.assign(output, "S01", "人工姓名")
    state = transcriber.load_state(output)
    for clips in state.pop("samples").values():
        speakers.sample_path(output, clips[0]).unlink()
    del state["tracks"]["timeline"]["parts"][0]["samples"]
    transcriber.save_state(output, state)
    raw = output / "transcript.md"
    polished = output / transcriber.POLISHED_MD
    for path in (raw, polished):
        path.write_text("已人工修改", encoding="utf8")
    monkeypatch.setattr(config, "get_api_key", lambda: pytest.fail("Should not need a key"))
    dlg = SpeakerDialog(output.parent)
    deadline = time.monotonic() + 15
    while dlg.busy and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.01)
    assert not dlg.busy and dlg.name.text() == "人工姓名"
    for row in (0, 1):
        dlg.people.setCurrentRow(row)
        assert dlg.clips.count() == 1 and dlg.preview.isEnabled()
    dlg.close()
    state = transcriber.load_state(output)
    assert not speakers.missing_samples(output, state)
    assert all(p.read_text(encoding="utf8") == "已人工修改" for p in (raw, polished))
    wav = speakers.sample_path(output, state["samples"]["S01"][0])
    preserved = speakers.sample_path(output, state["samples"]["S02"][0])
    stamp = preserved.stat().st_mtime_ns
    wav.unlink()
    assert speakers.missing_samples(output, state) == {"S01"}
    speakers.restore_samples(output, state)
    assert wav.is_file() and preserved.stat().st_mtime_ns == stamp
    wav.unlink()
    (output.parent / "system.mp3").unlink()
    with pytest.raises(ValueError, match="缺少 system.mp3"):
        speakers.restore_samples(output, state)


def test_dialog_reopen_and_switch(tmp_path, make_mp3, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from hoah_lite.speaker_dialog import SpeakerDialog
    from hoah_lite.main_window import MainWindow
    from hoah_lite.controller import Controller

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(config, "get_api_key", lambda: (None, None))
    output, _, _ = record(tmp_path, make_mp3, "meeting",
                          "[00:00:00 – 00:00:04] S01* system 测试")
    win = MainWindow(Controller(config.Settings()))
    assert win.speakers_btn.isHidden()
    win.model_box.setCurrentIndex(1)
    assert not win.speakers_btn.isHidden()
    dlg = SpeakerDialog(output.parent, win)
    assert dlg.preview.isEnabled() and dlg.clips.count() == 1
    played = []
    monkeypatch.setattr(dlg, "play", played.append)
    dlg.preview.click()
    assert played == [dlg.clips.currentData()]
    dlg.name.setText("小张")
    dlg.enroll_btn.click()
    assert dlg.profiles.count() == 1 and speakers.library()
    dlg.toggle_btn.click()
    assert not next(iter(speakers.library().values()))["enabled"]
    dlg.close()
    again = SpeakerDialog(output.parent, win)
    assert again.name.text() == "小张"
    again.clear_btn.click()
    assert not again.name.text()
    win.deleteLater()
    app.processEvents()
