"""Convert local recordings to self-contained, playable sessions."""

from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from . import audio, config
from .recorder import write_meta

AUDIO = "mp3 wav m4a aac flac ogg opus wma amr aif aiff caf m4b".split()
VIDEO = "mp4 mov mkv webm m4v avi".split()
EXTENSIONS = {f".{ext}" for ext in AUDIO + VIDEO}
FILE_FILTER = ";;".join(
    f"{label} ({' '.join('*.' + ext for ext in formats)})"
    for label, formats in (("录音和视频", AUDIO + VIDEO), ("音频", AUDIO), ("视频", VIDEO))
)


def import_recording(source: Path) -> Path:
    if source.suffix.lower() not in EXTENSIONS:
        raise ValueError("不支持此文件格式。")
    if not source.is_file():
        raise ValueError("文件不存在或无法读取。")

    root = config.sessions_dir()
    # Stage outside sessions so a refresh cannot expose an incomplete recording.
    with TemporaryDirectory(prefix="import-", dir=root.parent) as temp:
        staging = Path(temp) / "session"
        staging.mkdir()
        target = staging / "system.mp3"
        try:
            audio.run_ffmpeg([
                "-v", "error", "-xerror", "-protocol_whitelist", "file", "-i", str(source.resolve()),
                "-map", "0:a:0", "-map_metadata", "-1", "-map_chapters", "-1",
                "-ac", "1", "-ar", str(audio.SAMPLE_RATE), *audio.encoder_args(target),
            ])
            duration = audio.duration(target)
            if duration <= 0:
                raise audio.AudioError("音轨为空。")
        except audio.AudioError as exc:
            raise ValueError("无法读取音轨，请检查文件是否损坏、加密或没有声音轨道。") from exc

        now = datetime.now()
        write_meta(staging, {
            "source": "system", "tracks": ["system"], "imported_file": source.name,
            "started_at": now.isoformat(timespec="seconds"),
            "duration_sec": duration, "status": "recorded",
        })
        session = root / now.strftime("%Y%m%d-%H%M%S-%f")
        staging.rename(session)
        return session
