"""Astra-only voice samples, opt-in reference library, and local transcript names."""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from pathlib import Path

from . import audio, config, segment_review, transcriber, voice_index
from .timeline import HEADER, milliseconds

SAMPLE_LIMIT = 3
LABEL = re.compile(r"S\d{1,8}")


def _root() -> Path:
    return config.data_dir() / "speakers"


def library() -> dict:
    try:
        data = json.loads((_root() / "index.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict) or any(not re.fullmatch(r"[a-f0-9]{32}", k) for k in data):
        raise ValueError("讲话人库索引格式异常。")
    for key, person in data.items():
        # v1 used the person ID as the name of their only WAV file.
        person.setdefault("samples", [{"key": key, "track": ""}])
    return data


def _save(data: dict) -> None:
    root = _root()
    root.mkdir(exist_ok=True)
    path = root / "index.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def profile_path(key: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{32}", key):
        raise ValueError("无效的样本编号。")
    return _root() / f"{key}.wav"


def _check_name(name: str) -> str:
    name = name.strip()
    if not name or len(name) > 40 or not name.isprintable() or any(c in name for c in "【】"):
        raise ValueError("请输入 1–40 个可显示字符，不含【】。")
    return name


def enroll(name: str, sample: Path, *, track: str = "", origin: str = "") -> str:
    """Append a confirmed recording, retaining stable IDs and existing references."""
    name = _check_name(name)
    data = library()
    key = next((k for k, v in data.items() if v["name"].casefold() == name.casefold()), None)
    if key is None:
        key = uuid.uuid4().hex
        data[key] = {"name": name, "enabled": True, "samples": []}
    person = data[key]
    raw = sample.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    for entry in person["samples"]:
        path = profile_path(entry["key"])
        if path.exists() and (entry.get("digest") or hashlib.sha256(path.read_bytes()).hexdigest()) == digest:
            return key
    clip = uuid.uuid4().hex
    _root().mkdir(exist_ok=True)
    path = profile_path(clip)
    path.write_bytes(raw)
    person["samples"].append({"key": clip, "digest": digest, "track": track, "origin": origin})
    try:
        _save(data)
    except OSError:
        path.unlink(missing_ok=True)
        raise
    return key


def enable(key: str, enabled: bool) -> None:
    data = library()
    data[key]["enabled"] = enabled
    _save(data)


def remove(key: str, clip: str | None = None) -> None:
    data = library()
    samples = data[key]["samples"]
    deleted = [s["key"] for s in samples if clip is None or s["key"] == clip]
    data[key]["samples"] = [s for s in samples if s["key"] not in deleted]
    if not data[key]["samples"]:
        del data[key]
    _save(data)
    for k in deleted:
        profile_path(k).unlink(missing_ok=True)
    voice_index.forget(deleted, key if key not in data else None)


def index() -> voice_index.Index:
    return voice_index.Index(library(), profile_path)


def recognize(output: Path, state: dict, lookup: voice_index.Index | None = None, *, progress=None) -> None:
    state.pop("segment_review", None)
    if lookup is None:
        if not any(p["enabled"] for p in library().values()):
            state["recognition"] = {}
            state.pop("encoder", None)
            state.pop("index_warning", None)
            return
        lookup = index()
    results = {}
    before = lookup.skipped
    for label, samples in state.get("samples", {}).items():
        if label in state.get("aliases", {}):
            continue
        match = lookup.query([sample_path(output, item) for item in samples])
        if match:
            results[label] = match
    state["recognition"] = results
    state["encoder"] = lookup.encoder.version
    state["index_warning"] = lookup.encoder.warning
    if lookup.skipped_references or lookup.skipped > before:
        state["index_warning"] += (f" 已跳过无效样本，库内 {lookup.skipped_references} 个，"
                                   f"本场 {lookup.skipped - before} 个。")
    if lookup.vectors and lookup.encoder.version.startswith(voice_index.MODEL + ":"):
        try:
            state["segment_review"] = segment_review.review(output, state, lookup, names(state), progress)
        except (audio.AudioError, OSError, RuntimeError, ValueError) as exc:
            state["index_warning"] += f" 逐段声纹复核未完成。{exc}"


def review_session(output: Path, progress=None) -> dict:
    """Check an existing transcript without rematching global aliases or rewriting Markdown."""
    state = transcriber.load_state(output)
    if "timeline" not in state.get("tracks", {}) or not (output / "transcript.md").is_file():
        raise ValueError("请先完成本场 Astra 转写。")
    result = segment_review.review(output, state, index(), names(state), progress)
    latest = transcriber.load_state(output)
    if latest != state:
        raise ValueError("本场标注已更新，请重新复核。")
    state["segment_review"] = result
    transcriber.save_state(output, state)
    return result


def review_items(state: dict) -> dict:
    items = state.get("segment_review", {}).get("items", {})
    if not items:
        return {}
    try:
        people = library()
    except (OSError, ValueError):
        return {}
    active = {(key, person["name"], sample["key"]) for key, person in people.items()
              if person["enabled"] for sample in person["samples"]}
    display = names(state)
    return {k: item for k, item in items.items()
            if k not in state.get("segment_verified", {}) and k not in state.get("segment_speakers", {})
            and display.get(item["label"], "") == item["current"]
            and (item["suggestion"]["id"], item["suggestion"]["name"], item["suggestion"]["clip"]) in active}


def refresh(output: Path, lookup: voice_index.Index) -> bool:
    state = transcriber.load_state(output)
    if not (output / "transcript.md").is_file() or "timeline" not in state.get("tracks", {}):
        return False
    if missing_samples(output, state):
        restore_samples(output, state)
    recognize(output, state, lookup)
    save_names(output, state)
    return True


def confirm(output: Path, label: str, name: str, clips: list[dict]) -> None:
    state = transcriber.load_state(output)
    name = _check_name(name)
    available = state.get("samples", {}).get(label, [])
    if not clips or any(c not in available for c in clips):
        raise ValueError("请先选择本场有效的样本。")
    origin = output.parent.name + "/" + label
    ranking = state.get("recognition", {}).get(label, {}).get("top", [])
    previous = state.get("confirmed", {}).get(label)
    for item in clips:
        voice_index.validate_sample(sample_path(output, item))
    for item in clips:
        actual = enroll(name, sample_path(output, item), track=item["track"], origin=origin)
    # A later correction should not leave the same session's clips under a wrong identity.
    if previous and previous != actual:
        for entry in library().get(previous, {}).get("samples", []):
            if entry.get("origin") == origin:
                remove(previous, entry["key"])
    state.setdefault("aliases", {})[label] = name
    state.setdefault("confirmed", {})[label] = actual
    save_names(output, state)
    voice_index.feedback(output.parent.name, label, ranking, actual)


def confirmable(state: dict) -> dict:
    data = library()
    ready = {}
    for label, result in state.get("recognition", {}).items():
        if label in state.get("aliases", {}) or result["status"] != "auto":
            continue
        first = result["top"][0]
        person = data.get(first["id"])
        if (person and person["enabled"] and state.get("samples", {}).get(label)
                and any(s["key"] == first["clip"] for s in person["samples"])):
            ready[label] = person["name"]
    return ready


def sample_path(output: Path, sample: dict) -> Path:
    filename = sample["file"]
    if not re.fullmatch(r"S\d{1,8}-(system|microphone)-\d+-\d+\.wav", filename):
        raise ValueError("无效的会话样本文件名。")
    return output / "samples" / filename


def _original_segments(state: dict) -> dict:
    return {m[3]: (m[2], milliseconds(m[1][1:].split(" ")[0]))
            for part in state["tracks"]["timeline"]["parts"] for m in HEADER.finditer(part["text"])}


def _excluded_samples(state: dict) -> set:
    # Never offer a reassigned utterance for enrollment under its former speaker.
    edits = state.get("segment_speakers", {})
    if not edits:
        return set()
    return {original for key, original in _original_segments(state).items() if key in edits}


def _sample_options(state: dict) -> dict:
    options = {}
    for part in state["tracks"]["timeline"]["parts"]:
        for label, clips in part.get("samples", {}).items():
            options.setdefault(label, []).extend(clips)
        # Also support Astra transcripts created before the sample library existed.
        if "samples" not in part:
            for label, clip in part.get("voices", {}).items():
                options.setdefault(label, []).append(clip)
    excluded = _excluded_samples(state)
    for target, clip in segment_review.corrected_clips(state):
        options.setdefault(target, []).append(clip)
    return {label: [clip for clip in clips if (label, round(clip[1] * 1000)) not in excluded]
            for label, clips in options.items()}


def missing_samples(output: Path, state: dict) -> set[str]:
    """Distinguish unmaterialized references in old transcripts from absent speech."""
    saved = state.get("samples", {})
    return {label for label, clips in _sample_options(state).items()
            if clips and LABEL.fullmatch(label) and (not saved.get(label) or any(
                not sample_path(output, item).is_file() for item in saved[label]))}


def restore_samples(output: Path, state: dict) -> str:
    """Only regenerate local WAVs and their inventory. Never rewrite either manuscript."""
    missing = missing_samples(output, state)
    if not missing:
        return ""
    options = _sample_options(state)
    tracks = {clip[0] for label in missing for clip in options[label]}
    merged = {}
    for track in tracks:
        if track not in config.TRACK_LABELS:
            raise ValueError("旧稿中的音轨名称无效。")
        path = output.parent / f"{track}.mp3"
        if not path.is_file():
            raise ValueError(f"缺少 {path.name}，无法提取试听片段。请先恢复原录音。")
        stamp = state.get("sources", {}).get(track)
        stat = path.stat()
        if stamp and list(stamp) != [stat.st_mtime_ns, stat.st_size]:
            raise ValueError(f"{path.name} 与转写时的文件信息不一致，已暂停提取。请核对原录音。")
        merged[track] = path
    errors = extract(output, merged, state, only=missing)
    transcriber.save_state(output, state)
    if errors:
        return "部分试听片段提取失败。" + errors[0]
    count = sum(len(state["samples"].get(label, [])) for label in missing)
    return f"已在本机恢复 {count} 个试听片段。" if count else "候选片段过短或音量过低，未能提取。"


def extract(output: Path, merged: dict[str, Path], state: dict, *, only: set[str] | None = None) -> list[str]:
    """Save up to three clean, distinct excerpts per label. Reuse existing clips on resume."""
    options = _sample_options(state)
    samples = {} if only is None else {k: v for k, v in state.get("samples", {}).items() if k not in only}
    errors = []
    for label, clips in options.items():
        if not LABEL.fullmatch(label) or (only is not None and label not in only):
            continue
        saved = []
        for track, start, end in sorted(clips, key=lambda c: c[1] - c[2]):
            if track not in merged or end <= start:
                continue
            item = {"track": track, "start": start, "end": end,
                    "file": f"{label}-{track}-{round(start*1000)}-{round(end*1000)}.wav"}
            path = sample_path(output, item)
            try:
                # A redo can produce the same boundaries after the source was replaced.
                if not path.exists() or item not in state.get("samples", {}).get(label, []):
                    clip = audio.load_segment(merged[track], start, end - start)
                    if len(clip) < 1500 or clip.max_dBFS < audio.SILENT_MAX_DBFS:
                        continue
                    path.parent.mkdir(exist_ok=True)
                    tmp = path.with_suffix(".tmp")
                    with tmp.open("wb") as stream:
                        clip.export(stream, format="wav")
                    tmp.replace(path)
                saved.append(item)
            except (audio.AudioError, OSError) as exc:
                errors.append(f"{label}：{exc}")
                break
            if len(saved) == SAMPLE_LIMIT:
                break
        if saved:
            samples[label] = saved
    state["samples"] = samples
    return errors


def matches(parts: list[dict]) -> dict:
    """Do not name ambiguous matches, even if the conflict occurs across two windows."""
    candidates, owners = {}, {}
    for part in parts:
        for label, people in part.get("matches", {}).items():
            for person in people:
                candidates.setdefault(label, {})[person["id"]] = person
                owners.setdefault(person["id"], set()).add(label)
    unique = {}
    for label, people in candidates.items():
        if len(people) == 1:
            person = next(iter(people.values()))
            if len(owners[person["id"]]) == 1:
                unique[label] = person
    return unique


def names(state: dict) -> dict[str, str]:
    if "recognition" in state:
        matched = {label: r["top"][0] for label, r in state["recognition"].items() if r["status"] == "auto"}
    else:
        matched = matches(state["tracks"]["timeline"]["parts"])
    display = {label: p["name"] + "·自动" for label, p in matched.items()}
    display.update(state.get("aliases", {}))
    return display


def session_labels(state: dict) -> list[str]:
    labels = {s for p in state.get("tracks", {}).get("timeline", {}).get("parts", [])
              for s in p.get("labels", []) if LABEL.fullmatch(s)}
    labels.update(s for s in state.get("segment_speakers", {}).values() if LABEL.fullmatch(s))
    return sorted(labels, key=lambda s: int(s[1:]))


def correct_segments(output: Path, segments: list[str], target: str | None, *, name: str = "") -> None:
    """Apply per-event overrides. None restores each event's original Astra assignment."""
    state = transcriber.load_state(output)
    if "timeline" not in state.get("tracks", {}):
        raise ValueError("找不到 Astra 转写记录。")
    original = _original_segments(state)
    if not segments or any(key not in original for key in segments):
        raise ValueError("找不到选中的语段，请重新打开这场录音。")
    labels = session_labels(state)
    if name:
        name = _check_name(name)
        display = names(state)
        target = next((s for s in labels if display.get(s, "").removesuffix("·自动") == name), None)
        if not target:
            number = max((int(s[1:]) for s in set(labels) | set(state.get("aliases", {}))
                          if LABEL.fullmatch(s)), default=0) + 1
            target = f"S{number:02d}"
            state.setdefault("aliases", {})[target] = name
    elif target not in (None, "UNKNOWN") and target not in labels:
        raise ValueError("请先选择本场讲话人。")
    overrides = state.setdefault("segment_speakers", {})
    verified = state.setdefault("segment_verified", {})
    changes = {}
    invalidated = set()
    for key in segments:
        previous, start = original[key]
        old_target = overrides.get(key, previous)
        if target:
            verified[key] = target
        else:
            verified.pop(key, None)
        changes[key] = target or previous
        if changes[key] != old_target:
            invalidated.add((old_target, start))
        if changes[key] == previous:
            overrides.pop(key, None)
        else:
            overrides[key] = target
    excluded = _excluded_samples(state) | invalidated
    for label, samples in state.get("samples", {}).items():
        samples[:] = [s for s in samples if (label, round(s["start"] * 1000)) not in excluded]
    save_names(output, state, changes)


def keep_segment(output: Path, key: str) -> None:
    state = transcriber.load_state(output)
    item = review_items(state).get(key)
    if not item:
        raise ValueError("该复核建议已失效。")
    state.setdefault("segment_verified", {})[key] = item["label"]
    transcriber.save_state(output, state)


def render(text: str, state: dict, changes: dict | None = None) -> str:
    display = names(state)
    overrides = changes if changes is not None else state.get("segment_speakers", {})

    def header(m: re.Match) -> str:
        if changes is not None and m[3] not in changes:
            return m[0]
        label = overrides.get(m[3], m[2])
        name = display.get(label)
        return m[1] + label + (f"【{name}】" if name else "")

    return HEADER.sub(header, text)


def assign(output: Path, label: str, name: str) -> None:
    """An empty override explicitly suppresses an incorrect automatic suggestion."""
    state = transcriber.load_state(output)
    if label not in session_labels(state):
        raise ValueError("找不到这个讲话人，请重新打开会话。")
    state.setdefault("aliases", {})[label] = _check_name(name) if name else ""
    save_names(output, state)


def save_names(output: Path, state: dict, changes: dict | None = None) -> None:
    transcriber.save_state(output, state)
    for filename in ("transcript.md", transcriber.POLISHED_MD):
        path = output / filename
        if path.is_file():
            txt = path.read_text(encoding="utf-8")
            tmp = path.with_suffix(".tmp.md")
            tmp.write_text(render(txt, state, changes), encoding="utf-8")
            tmp.replace(path)
