"""Local speaker retrieval. Only explicitly enrolled clips enter the SQLite vector cache."""

from __future__ import annotations

import hashlib
import sqlite3
import tempfile
import wave
from contextlib import closing
from pathlib import Path

import numpy as np
import requests

from . import config

MODEL = "3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx"
DIM = 192
MODEL_HASHES = {
    "eda0bf86422a9725a3523d5a1d3d75dedf340664e0ba65cfc1c7b2a78b6cf0b5",
    "bf1a75b9930474cf3389ef415e6e5d38ca96fea4a3a00f7e301d080a58ee2239",
}
MODEL_URLS = (
    "https://huggingface.co/csukuangfj/speaker-embedding-models/resolve/main/" + MODEL,
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/" + MODEL,
)
FALLBACK = "MFCC-v1"
# Conservative initial gates, not probabilities or calibrated error rates.
AUTO_SCORE = 0.65
MIN_GAP = 0.12
REVIEW_SCORE = 0.30


def model_path() -> Path:
    local = config.PROJECT_ROOT / "models" / MODEL
    return local if local.is_file() else config.data_dir() / "models" / MODEL


def _verified_digest(path: Path) -> str:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest not in MODEL_HASHES:
        raise ValueError("权重 SHA-256 校验失败。")
    return digest


def install_model() -> Path:
    """Import an existing download or fetch only the public weights, then publish atomically."""
    dest = model_path()
    dest.parent.mkdir(parents=True, exist_ok=True)
    downloaded = Path.home() / "Downloads" / MODEL
    errors = []
    for source in ([downloaded] if downloaded.is_file() else []) + list(MODEL_URLS):
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".onnx", delete=False) as stream:
                tmp = Path(stream.name)
                if isinstance(source, Path):
                    stream.write(source.read_bytes())
                else:
                    with requests.get(source, stream=True, timeout=(8, 40)) as response:
                        response.raise_for_status()
                        for chunk in response.iter_content(1024 * 256):
                            stream.write(chunk)
                            if stream.tell() > 80_000_000:
                                raise ValueError("权重文件过大。")
            _verified_digest(tmp)
            _load(tmp)
            tmp.replace(dest)
            return dest
        except (OSError, ValueError, RuntimeError, requests.RequestException) as exc:
            errors.append(str(exc))
        finally:
            if tmp:
                tmp.unlink(missing_ok=True)
    raise ValueError(f"无法安装 ERes2NetV2。可下载 {MODEL} 到下载目录后重试。{errors[-1][:160]}")


def _load(path: Path):
    import sherpa_onnx

    options = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(path), num_threads=2, debug=False, provider="cpu")
    if not options.validate():
        raise ValueError("ERes2NetV2 配置无效。")
    net = sherpa_onnx.SpeakerEmbeddingExtractor(options)
    if net.dim != DIM:
        raise ValueError("ERes2NetV2 声纹维度不匹配。")
    return net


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
    return _validate(x)


def _validate(x: np.ndarray) -> np.ndarray:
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
        self.warning = "未安装 ERes2NetV2，当前仅提供离线候选。请在讲话人库中安装模型。"
        path = model_path()
        if path.is_file():
            try:
                digest = _verified_digest(path)
                self.net = _load(path)
                self.version = f"{MODEL}:{digest}"
                self.warning = ""
            except (ImportError, RuntimeError, OSError, ValueError) as exc:
                self.warning = f"ERes2NetV2 加载失败，已改用离线特征。{exc}"

    def encode(self, path: Path) -> np.ndarray:
        return self._encode(_read(path))

    def encode_pcm(self, pcm: np.ndarray) -> np.ndarray:
        return self._encode(_validate(pcm.astype(np.float32) / 32768))

    def _encode(self, x: np.ndarray) -> np.ndarray:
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
        return self.rank(queries)

    def rank(self, queries: list[np.ndarray], expected: str | None = None) -> dict:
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
        result = {"top": ranking[:3], "status": status, "count": len(queries), "confusion": confused}
        if expected in scores:
            result["expected_score"] = round(float(np.mean(scores[expected])), 4)
        return result
