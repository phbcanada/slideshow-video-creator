"""Project data model: audio tracks, images, and transitions, with JSON
(de)serialization for the renderer.

The GUI edits an in-memory Project. Project.save() writes the render
instructions to JSON; a separate renderer (render.py) consumes that JSON
and produces the final video. The editor never touches ffmpeg directly.

Schema (v2): images are ordered, and cut points between them are stored as
*transitions* — a nominal time ("at") plus a fade duration, expressed once
per transition rather than as separate start/end/fade_in/fade_out on each
clip. There is nothing else in the file that encodes the same overlap
twice, so hand-editing a single fade value can't put the file in an
inconsistent state the way the old start/end + fade_in/fade_out encoding
could. Absolute on-screen start/end per image is *derived* (see
Project.clips()), never stored.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Tuple


SCHEMA_VERSION = 2


@dataclass
class AudioTrack:
    path: str
    start: float = 0.0      # seconds, where this track begins on the master timeline
    volume: float = 1.0     # linear gain multiplier

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "AudioTrack":
        return cls(path=d["path"], start=d.get("start", 0.0), volume=d.get("volume", 1.0))


@dataclass
class ImageSlide:
    path: str
    fit: str = "contain"    # contain (default: whole image visible, padded) | cover (crop to fill) | stretch
    enabled: bool = True    # disabled images are kept in the file but skipped at render time

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ImageSlide":
        return cls(path=d["path"], fit=d.get("fit", "contain"), enabled=bool(d.get("enabled", True)))


@dataclass
class Transition:
    """Cut point between image i and image i+1.

    `at` is the nominal cut time on the master timeline (seconds). `fade`
    is the crossfade duration, centered on `at`: image i is on screen until
    at + fade/2, image i+1 starts at at - fade/2. fade=0 is a hard cut.
    """
    at: float
    fade: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Transition":
        return cls(at=float(d["at"]), fade=float(d.get("fade", 0.0)))


@dataclass
class Clip:
    """Derived, on-screen span for one image. Not stored in the JSON —
    produced by Project.clips() for the renderer to consume.
    """
    image: str
    start: float
    end: float
    fade_in: float = 0.0
    fade_out: float = 0.0
    fit: str = "contain"

    @property
    def duration(self) -> float:
        return self.end - self.start


VALID_COLOR_RE = re.compile(r"^(#[0-9a-fA-F]{3,8}|0x[0-9a-fA-F]{3,8}|[A-Za-z]+)$")


@dataclass
class Project:
    resolution: Tuple[int, int] = (1920, 1080)
    fps: int = 30
    duration: float = 0.0
    background_color: str = "black"   # padding/letterbox color for "contain"-fit images
    audio_tracks: List[AudioTrack] = field(default_factory=list)
    images: List[ImageSlide] = field(default_factory=list)
    transitions: List[Transition] = field(default_factory=list)
    version: int = SCHEMA_VERSION

    # -- derived --------------------------------------------------------
    def clips(self) -> List[Clip]:
        """Compute absolute on-screen start/end per image from images +
        transitions + duration. This is the only place start/end exist.
        """
        n = len(self.images)
        if n == 0:
            return []
        if n == 1:
            return [Clip(image=self.images[0].path, start=0.0, end=self.duration, fit=self.images[0].fit)]

        starts = [0.0] * n
        ends = [0.0] * n
        for i, t in enumerate(self.transitions):
            ends[i] = t.at + t.fade / 2
            starts[i + 1] = t.at - t.fade / 2
        ends[n - 1] = self.duration

        clips = []
        for i, img in enumerate(self.images):
            fade_in = self.transitions[i - 1].fade if i > 0 else 0.0
            fade_out = self.transitions[i].fade if i < n - 1 else 0.0
            clips.append(Clip(
                image=img.path, start=starts[i], end=ends[i],
                fade_in=fade_in, fade_out=fade_out, fit=img.fit,
            ))
        return clips

    def rendered_clips(self) -> List[Clip]:
        """clips(), minus disabled images, with the freed-up time absorbed
        by their neighbors so the result is gapless: where two surviving
        clips already overlapped (no disabled image sat between them) the
        original crossfade is kept as-is; where a disabled image left a
        hole, that hole is split evenly between the two neighbors with a
        hard cut at the midpoint. This is what render.py actually renders.
        """
        kept = [c for c, img in zip(self.clips(), self.images) if img.enabled]
        if not kept:
            return []
        result = [Clip(**vars(c)) for c in kept]
        for a, b in zip(result, result[1:]):
            gap = b.start - a.end
            if gap > 0:
                mid = a.end + gap / 2
                a.end, a.fade_out = mid, 0.0
                b.start, b.fade_in = mid, 0.0
        return result

    # -- validation -------------------------------------------------------
    def validate(self) -> List[str]:
        """Return a list of human-readable problems. Empty list == OK."""
        problems = []
        n = len(self.images)
        if n == 0:
            problems.append("Project has no images.")
        if len(self.transitions) != max(0, n - 1):
            problems.append(
                f"Expected {max(0, n - 1)} transitions for {n} images, found {len(self.transitions)}."
            )
        if self.duration <= 0:
            problems.append("Project duration must be > 0.")
        if not VALID_COLOR_RE.match(self.background_color or ""):
            problems.append(
                f"background_color {self.background_color!r} doesn't look like a valid ffmpeg "
                f"color (use a name like 'black', or #rrggbb / 0xrrggbb)."
            )

        for img in self.images:
            if img.fit not in ("contain", "cover", "stretch"):
                problems.append(f"Image {img.path!r} has invalid fit {img.fit!r} (expected contain/cover/stretch).")

        prev_at = 0.0
        for i, t in enumerate(self.transitions):
            if t.fade < 0:
                problems.append(f"Transition {i} has negative fade.")
            if not (0 <= t.at <= self.duration):
                problems.append(f"Transition {i} time {t.at:.2f}s is outside 0..{self.duration:.2f}s.")
            if i > 0 and t.at <= prev_at:
                problems.append(f"Transition {i} time ({t.at:.2f}s) is not after transition {i-1} ({prev_at:.2f}s).")
            prev_at = t.at

        for img in self.images:
            if not Path(img.path).exists():
                problems.append(f"Image not found: {img.path}")

        for t in self.audio_tracks:
            if not Path(t.path).exists():
                problems.append(f"Audio file not found: {t.path}")

        # Only derive clips (and check for collapsed/negative durations) once
        # the structural checks above pass, otherwise clips() itself may
        # raise or produce nonsense.
        if not problems:
            for c in self.clips():
                if c.duration <= 0:
                    problems.append(
                        f"Image {c.image!r} has non-positive on-screen duration "
                        f"({c.duration:.2f}s) — its neighboring fades overlap too much."
                    )
            if not any(img.enabled for img in self.images):
                problems.append("No enabled images to render.")

        return problems

    # -- (de)serialization --------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "resolution": list(self.resolution),
            "fps": self.fps,
            "duration": self.duration,
            "background_color": self.background_color,
            "audio_tracks": [t.to_dict() for t in self.audio_tracks],
            "images": [i.to_dict() for i in self.images],
            "transitions": [t.to_dict() for t in self.transitions],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Project":
        return cls(
            resolution=tuple(d.get("resolution", (1920, 1080))),
            fps=d.get("fps", 30),
            duration=float(d.get("duration", 0.0)),
            background_color=d.get("background_color", "black"),
            audio_tracks=[AudioTrack.from_dict(t) for t in d.get("audio_tracks", [])],
            images=[ImageSlide.from_dict(i) for i in d.get("images", [])],
            transitions=[Transition.from_dict(t) for t in d.get("transitions", [])],
            version=d.get("version", SCHEMA_VERSION),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Project":
        return cls.from_dict(json.loads(Path(path).read_text()))
