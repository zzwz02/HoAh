"""Local speaker retrieval. Only explicitly enrolled clips enter the SQLite vector cache."""

from __future__ import annotations

import hashlib
import sqlite3
import wave
from contextlib import closing
from pathlib import Path

import numpy as np

from . import config

MODEL = "wespeaker_zh_cnceleb_resnet34.onnx"
FALLBACK = "MFCC-v1"
# Conservative initial gates, not probabilities or calibrated error rates.
AUTO_SCORE = 0.65
MIN_GAP = 0.12
REVIEW_SCORE = 0.30


def model_path() -> Path:
    local = config.PROJECT_ROOT / "models" / MODEL
    return local if local.is_file() else config.data_dir() / "models" / MODEL


def _load(path: Path):
    import sherpa_onnx

    options = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(path), num_threads=2, debug=False, provider="cpu")
    if not options.validate():
        raise ValueError("WeSpeaker 配置无效。")
    return sherpa_onnx.SpeakerEmbeddingExtractor(options)


def _unit(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x)
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("声纹特征无效。")
    return np.asarray(x / norm, dtype=np.float32)


def _read(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) != (1, 16000, 2):
            raise ValueError("只支持 16 kHz 单声道 16 位 WAV 样本。")
        x = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768
    if x.size < 24000 or np.mean(np.abs(x) >= .999) > .03:
        raise ValueError("样本太短或削波过多。")
    rms = np.sqrt(np.mean(x[:x.size // 320 * 320].reshape(-1, 320) ** 2, axis=1))
    if np.count_nonzero(rms > max(.001, rms.max() * .04)) < 40:
        raise ValueError("样本有效声音太短。")
    return x


def validate_sample(path: Path) -> None:
    try:
        _read(path)
    except (wave.Error, EOFError) as exc:
        raise ValueError("样本文件损坏，请重新提取。") from exc


def _mfcc(x: np.ndarray) -> np.ndarray:
    """Offline spectral baseline. Never used for automatic naming."""
    frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::160]
    rms = np.mean(frames ** 2, axis=1)
    frames = frames[rms > rms.max() * .0016]
    frames = frames[:, 1:] - .97 * frames[:, :-1]
    power = abs(np.fft.rfft(frames * np.hanning(399), 512)) ** 2
    hz = 700 * (np.exp(np.linspace(np.log1p(60 / 700), np.log1p(7600 / 700), 34)) - 1)
    edges = hz[:, None]
    bins = np.fft.rfftfreq(512, 1 / 16000)
    slope = (bins - edges[:-1]) / np.diff(edges, axis=0)
    filters = np.maximum(0, np.minimum(slope[:-1], 1 - slope[1:]))
    dct = np.cos(np.pi / 32 * (np.arange(32)[:, None] + .5) * np.arange(1, 20))
    cepstra = np.log(power @ filters.T + 1e-10) @ dct
    corr = np.cov(cepstra.T)
    return _unit(np.r_[_unit(cepstra.mean(axis=0)), _unit(corr[np.triu_indices(19, 1)])])


class Encoder:
    def __init__(self):
        self.net = None
        self.version = FALLBACK
        self.warning = ""
        path = model_path()
        if path.is_file():
            try:
                self.net = _load(path)
                self.version = f"{MODEL}:{path.stat().st_mtime_ns}"
            except (ImportError, RuntimeError, OSError, ValueError) as exc:
                self.warning = f"WeSpeaker 加载失败，已改用离线特征。{exc}"

    def encode(self, path: Path) -> np.ndarray:
        x = _read(path)
        if self.net is None:
            return _mfcc(x)
        stream = self.net.create_stream()
        stream.accept_waveform(sample_rate=16000, waveform=x)
        stream.input_finished()
        if not self.net.is_ready(stream):
            raise ValueError("有效样本过短。")
        return _unit(np.asarray(self.net.compute(stream)))


def _db():
    root = config.data_dir() / "speakers"
    root.mkdir(exist_ok=True)
    db = sqlite3.connect(root / "vectors.sqlite3")
    db.execute("CREATE TABLE IF NOT EXISTS vectors (clip TEXT PRIMARY KEY, model TEXT, digest TEXT, vector BLOB)")
    db.execute("""CREATE TABLE IF NOT EXISTS feedback (
        session TEXT, label TEXT, predicted TEXT, actual TEXT, top3 TEXT, updated TEXT,
        PRIMARY KEY(session, label))""")
    return db


def forget(keys: list[str], person: str | None = None) -> None:
    with closing(_db()) as db, db:
        db.executemany("DELETE FROM vectors WHERE clip=?", [(k,) for k in keys])
        if person:
            db.execute("DELETE FROM feedback WHERE actual=? OR predicted=? OR instr(top3,?)>0",
                       (person, person, person))


def feedback(session: str, label: str, ranking: list[dict], actual: str) -> None:
    if not ranking:
        return
    with closing(_db()) as db, db:
        db.execute("""INSERT OR REPLACE INTO feedback VALUES(?,?,?,?,?,datetime('now'))""",
                   (session, label, ranking[0]["id"], actual, ",".join(r["id"] for r in ranking)))


def stats() -> tuple[int, int, int]:
    with closing(_db()) as db:
        return db.execute("""SELECT count(*),count(CASE WHEN predicted=actual THEN 1 END),
            count(CASE WHEN instr(top3,actual)>0 THEN 1 END) FROM feedback""").fetchone()


class Index:
    """Build normalized global and per-source centers from confirmed recordings only."""
    def __init__(self, people: dict, path_for, encoder=None):
        self.encoder = encoder or Encoder()
        self.people = people
        self.vectors = {}
        self.skipped = 0
        self.confusions = set()
        with closing(_db()) as db, db:
            self.confusions.update(frozenset(pair) for pair in db.execute(
                "SELECT predicted, actual FROM feedback WHERE predicted<>actual"))
            for key, person in people.items():
                if not person["enabled"]:
                    continue
                vectors, tracks, clips = [], [], []
                for sample in person["samples"]:
                    clip = sample["key"]
                    path = path_for(clip)
                    try:
                        digest = hashlib.sha256(path.read_bytes()).hexdigest()
                        row = db.execute("SELECT vector FROM vectors WHERE clip=? AND model=? AND digest=?",
                                         (clip, self.encoder.version, digest)).fetchone()
                        if row:
                            vec = np.frombuffer(row[0], dtype=np.float32)
                        else:
                            vec = np.asarray(self.encoder.encode(path), dtype=np.float32)
                            db.execute("INSERT OR REPLACE INTO vectors VALUES (?,?,?,?)",
                                       (clip, self.encoder.version, digest, vec.tobytes()))
                    except (OSError, EOFError, wave.Error, ValueError):
                        self.skipped += 1
                        continue
                    if vectors and max(np.dot(vec, v) for v in vectors) > .995:
                        continue
                    vectors.append(vec)
                    tracks.append(sample.get("track", ""))
                    clips.append(clip)
                if vectors:
                    matrix = np.stack(vectors)
                    centers = [_unit(matrix.mean(axis=0))]
                    for track in sorted(set(tracks)):
                        group = matrix[np.array(tracks) == track]
                        if track and len(group) >= 2:
                            centers.append(_unit(group.mean(axis=0)))
                    self.vectors[key] = (matrix, np.stack(centers), clips)
        self.skipped_references = self.skipped

    def query(self, paths: list[Path]) -> dict:
        queries = []
        for path in paths:
            try:
                queries.append(self.encoder.encode(path))
            except (OSError, EOFError, wave.Error, ValueError):
                self.skipped += 1
        if not queries or not self.vectors:
            return {}
        q = np.stack(queries)
        scores, ranking = {}, []
        for key, (samples, centers, clips) in self.vectors.items():
            similarities = q @ samples.T
            individual = similarities.max(axis=1)
            scores[key] = .55 * individual + .45 * (q @ centers.T).max(axis=1)
            ranking.append({"id": key, "name": self.people[key]["name"],
                            "score": round(float(np.mean(scores[key])), 4),
                            "clip": clips[int(similarities.mean(axis=0).argmax())]})
        ranking.sort(key=lambda item: -item["score"])
        first = ranking[0]
        lead = first["score"] - ranking[1]["score"] if len(ranking) > 1 else 2
        confused = any(frozenset((first["id"], other["id"])) in self.confusions for other in ranking[1:3])
        consistent = all(np.all(scores[first["id"]] > v) for k, v in scores.items() if k != first["id"])
        neural = self.encoder.version != FALLBACK
        auto = (neural and first["score"] >= AUTO_SCORE and lead >= MIN_GAP and consistent
                and not confused and float(min(scores[first["id"]])) >= .50)
        status = "auto" if auto else "unknown" if neural and first["score"] < REVIEW_SCORE else "review"
        return {"top": ranking[:3], "status": status, "count": len(queries), "confusion": confused}
