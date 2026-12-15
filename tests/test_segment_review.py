import hashlib
from pathlib import Path

import numpy as np
import pytest

from hoah_lite import astra, config, speakers, transcriber, voice_index
from .conftest import tone
from .test_speakers import write_wav


class StubEncoder:
    version = voice_index.MODEL + ":test"
    warning = ""

    def encode(self, path):
        return self.encode_pcm(voice_index._read(path))

    def encode_pcm(self, pcm):
        changes = np.count_nonzero(np.diff(np.signbit(pcm)))
        frequency = changes * 8000 / len(pcm)
        if 450 < frequency < 550:
            return np.array([.707, .707], dtype=np.float32)
        return np.array([1., 0.] if frequency < 450 else [0., 1.], dtype=np.float32)


@pytest.fixture
def meeting(tmp_path, make_mp3, monkeypatch):
    monkeypatch.setattr(config, "data_dir", lambda: tmp_path)
    monkeypatch.setattr(voice_index, "Encoder", StubEncoder)
    for name, freq in [("甲", 330), ("乙", 650)]:
        speakers.enroll(name, write_wav(tmp_path / "ref.wav", freq))
    folder = tmp_path / "meeting" / "astra"
    folder.mkdir(parents=True)
    make_mp3("meeting/system.mp3", tone(3, 330), tone(3, 650), tone(3, 500), tone(15, 650))
    part = astra.parse(
        "[00:00:00 – 00:00:03] S01 system 正确\n"
        "[00:00:03 – 00:00:06] S01 system 错配〔备注：归属存疑〕\n"
        "[00:00:06 – 00:00:09] S01 system 候选分数接近\n"
        "[00:00:09 – 00:00:12] UNKNOWN system 可能为已知讲话人\n"
        "[00:00:12 – 00:00:13] S01 system 太短\n"
        "[00:00:13 – 00:00:16] S01 system [听不清]\n"
        "[00:00:16 – 00:00:19] S01 system 重叠一\n"
        "[00:00:18 – 00:00:21] S02 system 重叠二\n"
        "[00:00:21 – 00:00:24] S01 system 已经人工修正",
        {"start": 0, "active": {"system": 24}}, 1)
    state = {"tracks": {"timeline": {"parts": [part]}}, "aliases": {"S01": "甲", "S02": "乙"},
             "segment_speakers": {"0009": "S02"}}
    transcriber.save_state(folder, state)
    for file in ["transcript.md", transcriber.POLISHED_MD]:
        (folder / file).write_text(speakers.render(part["text"], state), encoding="utf8")
    return folder


def test_review_filters_weak_and_protected_utterances(meeting):
    before = (meeting / "transcript.md").read_bytes()
    report = speakers.review_session(meeting)
    assert (meeting / "transcript.md").read_bytes() == before
    assert report["checked"] == 4
    assert report["skipped"] == {"过短": 1, "人工确认": 1, "重叠或听不清": 3}
    assert set(report["items"]) == {"0002", "0004"}
    item = report["items"]["0002"]
    assert item["type"] == "conflict" and item["expected_score"] == 0
    assert item["suggestion"]["name"] == "乙"
    assert report["items"]["0004"]["type"] == "candidate"
    speakers.keep_segment(meeting, "0002")
    speakers.correct_segments(meeting, ["0004"], None, name="乙")
    state = transcriber.load_state(meeting)
    assert not speakers.review_items(state)
    speakers.recognize(meeting, state)
    assert not state["segment_review"]["items"]
    assert state["segment_review"]["skipped"]["人工确认"] == 3
    assert state["segment_speakers"] == {"0004": "S02", "0009": "S02"}
    assert not list(meeting.glob("**/*.wav"))


def test_corrected_speaker_has_preview_but_is_not_enrolled(meeting):
    speakers.correct_segments(meeting, ["0002", "0007"], None, name="丙")
    state = transcriber.load_state(meeting)
    assert "S03" in speakers.missing_samples(meeting, state)
    speakers.restore_samples(meeting, state)
    assert [s["start"] for s in state["samples"]["S03"]] == [3]
    assert len(speakers.library()) == 2
    speakers.correct_segments(meeting, ["0002"], None)
    assert not transcriber.load_state(meeting)["samples"].get("S03")


def test_review_discards_unavailable_suggestions(meeting):
    report = speakers.review_session(meeting)
    state = transcriber.load_state(meeting)
    best = report["items"]["0002"]["suggestion"]
    speakers.enable(best["id"], False)
    assert not speakers.review_items(state)
    speakers.enable(best["id"], True)
    assert speakers.review_items(state)
    speakers.remove(best["id"], best["clip"])
    assert not speakers.review_items(state)


def test_review_requires_agreement_across_tracks_and_long_turns(meeting, make_mp3):
    make_mp3("meeting/microphone.mp3", tone(24, 650))
    state = transcriber.load_state(meeting)
    part = astra.parse(
        "[00:00:00 – 00:00:03] S01 both 两条音轨不一致\n"
        "[00:00:03 – 00:00:06] S01 both 两条音轨一致\n"
        "[00:00:06 – 00:00:14.200] S01 system 前后声音不一致\n"
        "[00:00:15 – 00:00:24] S01 system 前后声音一致",
        {"start": 0, "active": {"system": 24, "microphone": 24}}, 1)
    state["tracks"]["timeline"]["parts"] = [part]
    transcriber.save_state(meeting, state)
    report = speakers.review_session(meeting)
    assert report["checked"] == 4
    assert set(report["items"]) == {"0002", "0004"}


def test_review_cancel_and_changed_recording(meeting):
    before = (meeting / "transcript.json").read_bytes()

    def cancel(*args):
        raise InterruptedError()

    with pytest.raises(InterruptedError):
        speakers.review_session(meeting, cancel)
    assert (meeting / "transcript.json").read_bytes() == before
    state = transcriber.load_state(meeting)
    state["sources"] = {"system": [100, 100]}
    transcriber.save_state(meeting, state)
    with pytest.raises(ValueError, match="音源不一致"):
        speakers.review_session(meeting)


def test_review_ui_and_accept(meeting, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from hoah_lite.playback import PlaybackBar
    from hoah_lite.review_bar import ReviewBar
    from hoah_lite.speaker_dialog import SegmentDialog
    from hoah_lite.widgets import TranscriptView

    app = QApplication.instance() or QApplication([])
    view = TranscriptView()
    playback = PlaybackBar(view)
    playback.load(meeting.parent)
    playback.slider.setMaximum(24000)
    view.setPlainText((meeting / "transcript.md").read_text(encoding="utf8"))
    bar = ReviewBar(view, playback)
    bar.load(meeting)
    bar.run_review()
    assert bar.list.count() == 2 and playback.position == 3000
    assert len(view._review_marks) == 2
    dlg = SegmentDialog(meeting, ["0002"])
    dlg.target.setCurrentIndex(dlg.target.findData("accept_suggestion"))
    dlg.save_btn.click()
    assert dlg.result()
    for file in ["transcript.md", transcriber.POLISHED_MD]:
        text = (meeting / file).read_text(encoding="utf8")
        assert "S02【乙】 (0002)" in text and "S01【甲】 (0001)" in text
    bar.load(meeting)
    assert bar.list.count() == 1 and len(view._review_marks) == 1
    bar.close()
    playback.load(None)
    playback.close()
    app.processEvents()


def test_cache_rebuild_for_new_model_and_missing_model(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "data_dir", lambda: tmp_path)
    key = speakers.enroll("甲", write_wav(tmp_path / "old.wav", 330))
    clip = speakers.library()[key]["samples"][0]["key"]
    digest = hashlib.sha256(speakers.profile_path(clip).read_bytes()).hexdigest()
    db = voice_index._db()
    with db:
        db.execute("INSERT INTO vectors VALUES (?,?,?,?)", (clip, "test-encoder-v1", digest,
                                                           np.ones(3, dtype=np.float32).tobytes()))
    db.close()
    lookup = voice_index.Index(speakers.library(), speakers.profile_path, StubEncoder())
    assert lookup.vectors[key][0].shape == (1, 2)
    assert speakers.profile_path(clip).is_file()
    monkeypatch.setattr(voice_index, "model_path", lambda: tmp_path / "missing.onnx")
    assert voice_index.Encoder().version == voice_index.FALLBACK


def test_model_import_verifies_download_before_replacing(tmp_path, monkeypatch):
    dest = tmp_path / "models" / voice_index.MODEL
    download = tmp_path / "Downloads" / voice_index.MODEL
    dest.parent.mkdir()
    download.parent.mkdir()
    dest.write_bytes(b"keep")
    download.write_bytes(b"test-model")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(voice_index, "model_path", lambda: dest)
    monkeypatch.setattr(voice_index, "MODEL_URLS", ())
    assert "SHA-256" in voice_index.Encoder().warning
    with pytest.raises(ValueError, match="SHA-256"):
        voice_index.install_model()
    assert dest.read_bytes() == b"keep"
    monkeypatch.setattr(voice_index, "MODEL_HASHES", {hashlib.sha256(download.read_bytes()).hexdigest()})
    monkeypatch.setattr(voice_index, "_load", lambda p: None)
    assert voice_index.install_model().read_bytes() == download.read_bytes()
