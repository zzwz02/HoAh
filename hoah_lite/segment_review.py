"""Conservative per-utterance speaker checks. No new audio files or automatic edits."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from . import audio, config, voice_index
from .timeline import HEADER, Timeline

MIN_MS = 2000
MAX_MS = 8000
WINDOW_MS = 120_000
_TRACK = {title: track for track, title in config.TRACK_LABELS.items()}


def _overlaps(cues):
    latest_end = 0
    for i, cue in enumerate(cues):
        end = cue.end or cue.start
        yield cue.start < latest_end or (i + 1 < len(cues) and cues[i + 1].start < end)
        latest_end = max(latest_end, end)


def corrected_clips(state: dict):
    """Offer clean, manually reassigned turns for preview, never automatic enrollment."""
    edits = state.get("segment_speakers", {})
    if not edits:
        return
    parts = state["tracks"]["timeline"]["parts"]
    text = "\n\n".join(p.get("text", "") for p in parts)
    lines = text.split("\n")
    cues = Timeline(text).ordered
    for cue, overlap in zip(cues, _overlaps(cues)):
        target = edits.get(cue.segment)
        if not target or not target.startswith("S") or overlap or not cue.end or cue.end - cue.start < MIN_MS:
            continue
        words = "".join(lines[cue.first + 1:cue.last + 1])
        track = _TRACK.get(lines[cue.first].rsplit(" · ", 1)[-1].strip())
        if track and words.strip() and "[" not in words:
            yield target, [track, cue.start / 1000, min(cue.end, cue.start + 5000) / 1000]


class _AudioWindow:
    """Decode a bounded lookahead once per track instead of launching ffmpeg per utterance."""
    def __init__(self, session: Path, sources: dict):
        self.session = session
        self.sources = sources
        self.windows = {}

    def slice(self, track, start, end):
        offset, samples = self.windows.get(track, (0, ()))
        rate = audio.SAMPLE_RATE // 1000
        if start < offset or (end - offset) * rate > len(samples):
            path = self.session / f"{track}.mp3"
            stamp = self.sources.get(track)
            if stamp:
                stat = path.stat()
                if list(stamp) != [stat.st_mtime_ns, stat.st_size]:
                    raise ValueError(f"{path.name} 与原稿音源不一致，已暂停复核。")
            clip = audio.load_segment(path, start / 1000, WINDOW_MS / 1000)
            offset, samples = start, np.frombuffer(clip.raw_data, dtype="<i2")
            self.windows[track] = offset, samples
        return samples[(start - offset) * rate:(end - offset) * rate]


def review(output: Path, state: dict, lookup: voice_index.Index, display: dict, progress=None) -> dict:
    if lookup.encoder.version == voice_index.FALLBACK:
        raise ValueError(lookup.encoder.warning or "请先安装 ERes2NetV2。")
    if not lookup.vectors:
        raise ValueError("请先在讲话人库中确认并启用参考样本。")
    parts = state["tracks"]["timeline"]["parts"]
    text = "\n\n".join(p.get("text", "") for p in parts)
    lines = text.split("\n")
    cues = Timeline(text).ordered
    windows = _AudioWindow(output.parent, state.get("sources", {}))
    people = {lookup.people[k]["name"].casefold(): k for k in lookup.vectors}
    skipped = Counter()
    items = {}
    checked = 0
    for i, (cue, overlap) in enumerate(zip(cues, _overlaps(cues))):
        if progress and i % 10 == 0:
            progress(i, len(cues))
        key, start, end = cue.segment, cue.start, cue.end
        if end is None:
            continue
        if not key:
            continue
        if key in state.get("segment_speakers", {}) or key in state.get("segment_verified", {}):
            skipped["人工确认"] += 1
            continue
        words = "".join(lines[cue.first + 1:cue.last + 1])
        if overlap or "[重叠" in words or "[听不清" in words or not words.strip():
            skipped["重叠或听不清"] += 1
            continue
        if end - start < MIN_MS:
            skipped["过短"] += 1
            continue
        header = lines[cue.first]
        label = HEADER.match(header)[2]
        source = header.rsplit(" · ", 1)[-1].strip()
        tracks = list(config.TRACK_LABELS) if source == "双轨" else [_TRACK.get(source)]
        # For long turns require usable evidence from both ends of a track.
        span = min(MAX_MS, (end - start) // 2)
        bounds = [(start, end)] if end - start <= MAX_MS else [(start, start + span), (end - span, end)]
        queries = []
        for track in tracks:
            if not track:
                continue
            vectors = []
            for left, right in bounds:
                pcm = windows.slice(track, left, right)
                try:
                    vectors.append(lookup.encoder.encode_pcm(pcm))
                except ValueError:
                    break
            else:
                queries.extend(vectors)
        if not queries:
            skipped["声音质量不足"] += 1
            continue
        current = display.get(label, "")
        expected = people.get(current.removesuffix("·自动").casefold())
        result = lookup.rank(queries, expected)
        checked += 1
        best = result["top"][0]
        if result["status"] != "auto" or best["id"] == expected:
            continue
        items[key] = {"label": label, "current": current, "expected_score": result.get("expected_score"),
                      "suggestion": best, "start": start, "type": "conflict" if expected else "candidate"}
    if progress:
        progress(len(cues), len(cues))
    return {"model": lookup.encoder.version, "items": items, "checked": checked, "skipped": dict(skipped)}
