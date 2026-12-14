"""Map timestamps in existing Markdown drafts to plain-text document blocks."""

from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass
from itertools import accumulate

from .config import TRACK_LABELS

_CLOCK = r"(\d+:[0-5]\d:[0-5]\d(?:\.\d{1,3})?)"
_STAMP = re.compile(rf"^\[{_CLOCK}(?:\s*[-–—]\s*{_CLOCK})?\](?:\s|$)")
_TRACKS = {f"## {title}": key for key, title in TRACK_LABELS.items()}
HEADER = re.compile(r"^(\[\d{2,}:\d\d:\d\d\.\d{3} – \d{2,}:\d\d:\d\d\.\d{3}\] )([SC]\d+|UNKNOWN)"
                    r"(?:【[^】\n]*】)?(?= \((\d+)\) · )", re.MULTILINE)


def milliseconds(stamp: str) -> int:
    hours, minutes, seconds = stamp.split(":")
    return (int(hours) * 3600 + int(minutes) * 60) * 1000 + round(float(seconds) * 1000)


@dataclass
class Cue:
    start: int
    end: int | None
    first: int
    last: int
    track: str | None
    segment: str | None


class Timeline:
    def __init__(self, text: str):
        self.rows = []
        track = current = None
        for row, line in enumerate(text.split("\n")):
            if line.startswith("## ") or line == "---":
                if line not in _TRACKS:
                    break  # the corrections appendix is never a speech event
                track = _TRACKS[line]
                current = None
                continue
            match = _STAMP.match(line)
            if match:
                start = milliseconds(match[1])
                end = milliseconds(match[2]) if match[2] else None
                if current and current.end is None:
                    current.end = start
                current = None
                if end is None or start < end:
                    header = HEADER.match(line)
                    current = Cue(start, end, row, row, track, header[3] if header else None)
                    self.rows.append(current)
            elif current and line.strip():
                current.last = row
        self.ordered = sorted(self.rows, key=lambda c: c.start)
        # Intervals can overlap and a longer utterance may outlast several later ones.
        self.ends = list(accumulate((c.end if c.end is not None else float("inf")
                                     for c in self.ordered), max))

    def __bool__(self):
        return bool(self.rows)

    def at_row(self, row: int) -> Cue | None:
        i = bisect_right(self.rows, row, key=lambda c: c.first) - 1
        return self.rows[i] if i >= 0 and row <= self.rows[i].last else None

    def active(self, ms: int, track: str | None) -> list[Cue]:
        lo = bisect_right(self.ends, ms)
        hi = bisect_right(self.ordered, ms, key=lambda c: c.start)
        return [c for c in self.ordered[lo:hi] if (c.end is None or ms < c.end)
                and (not c.track or track in (None, "both", c.track))]

    def near_gap(self, ms: int) -> Cue | None:
        """In a pause, keep the next timestamp in view without marking it as active."""
        if not self.rows or ms < 0 or self.rows[0].track:
            return None
        i = bisect_right(self.ordered, ms, key=lambda c: c.start)
        return self.ordered[min(i, len(self.ordered) - 1)]
