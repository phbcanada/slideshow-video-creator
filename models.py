# Copyright (c) 2026 Paul H. Breslin
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.
#

"""Project data model: audio tracks, images, and transitions, with JSON
(de)serialization for the renderer.

The GUI edits an in-memory Project. Project.save() writes the render
instructions to JSON; a separate renderer (render.py) consumes that JSON
and produces the final video. The editor never touches ffmpeg directly.

Schema (v3): images are ordered, and each image owns exactly one
*transition* — its own "exit marker" — giving N transitions for N images
(not N-1). For every image but the last, the transition's `at` is the cut
point shared with the next image, and its fade is a normal, symmetric
crossfade centered on `at`. The *last* image's transition is different: it
has no "next image" to share a cut with, so it instead marks that image's
own exit from the whole slideshow — `at` defaults to the full project
duration (so by default it behaves exactly like a hard stop at the end,
identical to the old N-1 scheme) but can be dragged earlier and given a
fade, which fades that final image out to `background_color` instead of
crossfading into anything. There is nothing else in the file that encodes
the same overlap twice, so hand-editing a single fade value can't put the
file in an inconsistent state the way the old start/end + fade_in/fade_out
encoding could. Absolute on-screen start/end per image is *derived* (see
Project.clips()), never stored.

Older files saved under the previous N-1-transition scheme are migrated on
load (see Project.from_dict()): a trailing transition is appended at
`at=duration, fade=0`, which reproduces the old file's exact visual/render
behavior under the new scheme.

Intro/outro title cards (intro_outro.py) are deliberately *not* part of
this schema — that config lives in its own separate JSON file, loaded only
when a "Render with Titles" pass is requested (see render.py's
`titles_config_path` and MainWindow.render_with_titles()). Keeping it out
of the project file means an ordinary render never pays for it (loading
Pillow/matplotlib, probing the intermediate file, compositing) unless it's
actually been asked for.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Tuple


SCHEMA_VERSION = 3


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
    """Image i's own exit marker — there is exactly one of these per image,
    including the last.

    For every image but the last, `at` is the cut point shared with image
    i+1, and `fade` is a symmetric crossfade centered on `at`: image i is
    on screen until at + fade/2, image i+1 starts at at - fade/2. fade=0 is
    a hard cut.

    For the *last* image, there's no next image to share a cut with, so
    `at`/`fade` instead describe that image's own exit from the slideshow:
    the fade happens entirely *before* `at` (image visible until
    at - fade, then fading to `background_color`, fully faded by `at`) and
    `at` defaults to the full project duration with fade=0 — a hard stop
    at the very end, i.e. no visible change from before this image had its
    own marker at all.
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

        Assumes len(transitions) == len(images) (one exit marker per
        image, including the last) — validate() checks this, and
        from_dict() migrates older N-1-transition files up to it on load,
        so by the time this runs the invariant should already hold.
        """
        n = len(self.images)
        if n == 0:
            return []

        starts = [0.0] * n
        ends = [0.0] * n
        for i in range(n - 1):
            t = self.transitions[i]
            ends[i] = t.at + t.fade / 2
            starts[i + 1] = t.at - t.fade / 2
        # Last image's own exit marker: asymmetric, unlike the shared
        # interior cuts above — the fade happens entirely *before* `at`
        # (fading to background_color, see render.py), so the clip's own
        # end is simply `at`, not `at + fade/2`.
        ends[n - 1] = self.transitions[n - 1].at

        clips = []
        for i, img in enumerate(self.images):
            fade_in = self.transitions[i - 1].fade if i > 0 else 0.0
            fade_out = self.transitions[i].fade
            clips.append(Clip(
                image=img.path, start=starts[i], end=ends[i],
                fade_in=fade_in, fade_out=fade_out, fit=img.fit,
            ))
        return clips

    def rendered_clips(self) -> List[Clip]:
        """What render.py actually renders: disabled images have *zero*
        effect on surviving images' timing, as if they (and their own
        transition markers) had simply been deleted from the project
        outright, rather than merely hidden. They're kept in the file only
        so the user can re-enable one later without having lost its own
        marker — but while disabled, neither their own on-screen time nor
        their own marker plays any part in this computation.

        Concretely: this re-runs the same boundary math as clips() above
        (each surviving image's own marker describes its exit into
        whatever is now its immediate successor), but over the *enabled-
        only* subsequence of (image, transition) pairs, rather than over
        the full list. A surviving image's own marker always describes its
        exit into the next surviving image, no matter how many disabled
        images used to sit in between — so two enabled images that were
        never adjacent in the authored list can end up directly crossfaded
        into each other here, using the earlier image's own fade value.

        The one exception: if everything *after* the last surviving image
        is disabled, that image implicitly becomes the new last image of
        the show. Reinterpreting whatever mid-show crossfade value its own
        marker happened to hold under the true-last-image's asymmetric
        "fade to background before `at`" rule would be surprising, so it
        instead gets the same default a genuinely-last image gets: play
        out to `duration` with no fade, exactly as if its own marker had
        never been set at all.
        """
        n = len(self.images)
        enabled_idx = [i for i, img in enumerate(self.images) if img.enabled]
        if not enabled_idx:
            return []

        m = len(enabled_idx)
        starts = [0.0] * m
        ends = [0.0] * m
        for k in range(m - 1):
            t = self.transitions[enabled_idx[k]]
            ends[k] = t.at + t.fade / 2
            starts[k + 1] = t.at - t.fade / 2

        last_i = enabled_idx[-1]
        is_true_last = last_i == n - 1
        ends[m - 1] = self.transitions[last_i].at if is_true_last else self.duration

        clips = []
        for k, i in enumerate(enabled_idx):
            img = self.images[i]
            fade_in = self.transitions[enabled_idx[k - 1]].fade if k > 0 else 0.0
            if k == m - 1:
                fade_out = self.transitions[i].fade if is_true_last else 0.0
            else:
                fade_out = self.transitions[i].fade
            clips.append(Clip(
                image=img.path, start=starts[k], end=ends[k],
                fade_in=fade_in, fade_out=fade_out, fit=img.fit,
            ))
        return clips

    # -- validation -------------------------------------------------------
    def validate(self) -> List[str]:
        """Return a list of human-readable problems. Empty list == OK."""
        problems = []
        n = len(self.images)
        if n == 0:
            problems.append("Project has no images.")
        if len(self.transitions) != n:
            problems.append(
                f"Expected {n} transitions (one exit marker per image) for {n} images, "
                f"found {len(self.transitions)}."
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
            clips = self.clips()
            for i, c in enumerate(clips):
                if c.duration <= 0:
                    problems.append(
                        f"Image {c.image!r} has non-positive on-screen duration "
                        f"({c.duration:.2f}s) — its neighboring fades overlap too much."
                    )
                elif i == len(clips) - 1 and c.fade_out > c.duration + 1e-9:
                    # The last image's exit fade is asymmetric (entirely
                    # before its cut time, see Transition's docstring) —
                    # unlike an interior crossfade, there's no neighbor on
                    # the other side to share the overlap with, so the
                    # fade has to fit inside this clip's own duration or
                    # it'll be cut off mid-fade rather than reaching
                    # background_color in time.
                    problems.append(
                        f"Image {c.image!r}'s exit fade ({c.fade_out:.2f}s) is longer than its "
                        f"own on-screen duration ({c.duration:.2f}s) — shorten the fade or give "
                        f"the image more on-screen time."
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
        duration = float(d.get("duration", 0.0))
        images = [ImageSlide.from_dict(i) for i in d.get("images", [])]
        transitions = [Transition.from_dict(t) for t in d.get("transitions", [])]

        # Migrate older files saved under the N-1-transition scheme (no
        # marker of its own for the last image) up to the current
        # N-transition scheme, by giving the last image the marker it
        # implicitly always had: a hard stop at the end of the project.
        # This reproduces the old file's exact visual/render behavior.
        if images and len(transitions) == len(images) - 1:
            transitions.append(Transition(at=duration, fade=0.0))

        return cls(
            resolution=tuple(d.get("resolution", (1920, 1080))),
            fps=d.get("fps", 30),
            duration=duration,
            background_color=d.get("background_color", "black"),
            audio_tracks=[AudioTrack.from_dict(t) for t in d.get("audio_tracks", [])],
            images=images,
            transitions=transitions,
            version=d.get("version", SCHEMA_VERSION),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Project":
        return cls.from_dict(json.loads(Path(path).read_text()))
