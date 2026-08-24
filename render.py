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

"""Standalone renderer: reads a Project JSON file and produces a video with
ffmpeg. Fully decoupled from the GUI — run as:

    python render.py project.json output.mp4

Crossfades are built with ffmpeg's `xfade` filter, chained sequentially.
Each image becomes a still-image video input trimmed to its own on-screen
duration (clip.end - clip.start), scaled/padded to the project resolution.
The offset for the Nth transition is `clip[N+1].start - clip[0].start`
(the transition begins exactly when the next clip's timeline slot begins);
its duration is the overlap between the two clips, which should equal
min(fade_out, fade_in) per Project.validate().

For projects with more than BATCH_SIZE images, that whole xfade chain is
NOT built as a single ffmpeg command — see _render_large()'s docstring for
why, and how it's split into batches and stitched back together instead.

Optionally, pass --titles/-t pointing at a *separate* intro/outro JSON
config (see intro_outro.py's module docstring for its shape) to add a
title-card wrapping pass:

    python render.py project.json output.mp4 --titles titles.json

That config is deliberately not part of the project JSON — it's meant to
be added late, once a video is close to final, so an ordinary render never
pays for it (loading Pillow/matplotlib, probing the intermediate file,
compositing) unless it's actually been asked for. When --titles is given,
the slideshow is rendered to a temporary file first and then wrapped via
intro_outro.add_intro_outro() to produce the requested output — that
wrapping step needs an actual rendered video to probe (for its width/
height/fps), so it can't happen any earlier. Without --titles, rendering
goes straight to the requested output path, same as always.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from models import Project, Clip
from intro_outro import add_intro_outro

# ffmpeg's xfade filter requires a nonzero duration. A true hard cut (fade=0)
# gets floored to this instead — one or two frames, imperceptible as a
# crossfade but keeps every transition in the chain using the same filter.
# (Earlier this used `concat` for near-zero overlaps and `xfade` for real
# ones, chained together — but concat's output has a different internal
# timebase than xfade expects, so mixing them in one chain makes ffmpeg
# fail with "First input link main timebase ... do not match ... xfade
# timebase". Always using xfade sidesteps that entirely.)
MIN_XFADE = 0.05

# Max number of images rendered in a single ffmpeg xfade chain. A single
# `-filter_complex` graph built from `-loop 1 -i img` for every image, all
# chained together, needs every one of those inputs to stay decodable for
# the whole process — ffmpeg does not appear to release a looped image
# input's memory once its own footage has been consumed by the chain, even
# though only ~2 inputs are ever actively needed at once. For a handful of
# images this is unnoticeable; for enough real (multi-megapixel) photos it
# exhausts memory, confirmed via direct reproduction (SIGKILL on 100+
# simultaneous inputs). 10 is a conservative default; pass --batch-size on
# the command line to tune it for a specific machine/project (a smaller
# value trades render speed — more batches means more passes — for a
# smaller peak-memory footprint per pass).
BATCH_SIZE = 10

# Safety net: each batch's rendered segment is probed with ffprobe right
# after rendering and re-rendered if its actual duration doesn't match
# what the clip math says it should be. This mainly protects against
# genuinely transient issues (system load, disk hiccups); a batch that's
# *deterministically* wrong won't be fixed by retrying at the same size —
# see _render_segment_robust()'s bisection fallback for that case. Either
# way, this turns a silent wrong-content render into a clean retry or a
# loud, specific error, instead of a video that quietly skips content.
MAX_BATCH_ATTEMPTS = 3
BATCH_DURATION_TOLERANCE = 0.5  # seconds; well above ordinary frame-quantization noise


def _probe_duration(path: Path) -> float:
    """Return a media file's duration in seconds via ffprobe, or 0.0 if it
    can't be determined (e.g. a missing/zero-byte/corrupt file)."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True, text=True, check=True,
        )
        return float(out.stdout.strip())
    except (subprocess.CalledProcessError, ValueError):
        return 0.0


def _scale_pad_filter(w: int, h: int, fit: str, bg: str = "black") -> str:
    if fit == "stretch":
        return f"scale={w}:{h},setsar=1"
    if fit == "cover":
        # Fills the frame, cropping anything that doesn't fit.
        return (
            f"scale={w}:{h}:force_original_aspect_ratio=increase,"
            f"crop={w}:{h},setsar=1"
        )
    # "contain" (default): the whole image is visible, letterboxed/pillarboxed
    # with `bg` filling the remaining frame instead of cropping.
    return (
        f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
        f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color={bg},setsar=1"
    )


def _clip_chain_filters(
    clips: list[Clip], w: int, h: int, fps: int, background_color: str, tail_fade: bool,
) -> tuple[list[str], str, float]:
    """Build the per-clip scale/pad filters plus the chained xfade filters
    for a contiguous run of clips, treating clips[0].start as local time 0
    regardless of where it actually sits on the project's timeline. Shared
    by both the single-pass whole-project path and each batch's own
    sub-render in _render_large().

    tail_fade: only True for the run that contains the project's true
    final clip — applies the fade-to-background treatment (see
    Project.clips()'s docstring) to *its* last clip. A batch that doesn't
    contain the true final clip must never do this to its own last clip
    (that "last clip" is just the batch boundary, not the end of the
    show) — see _render_large().

    Returns (filter_parts, final_label, local_duration) — local_duration
    is this run's own natural length in its own local time.
    """
    t0 = clips[0].start
    filter_parts = []
    for i, c in enumerate(clips):
        vf = _scale_pad_filter(w, h, c.fit, background_color)
        # No `fps=` filter here: each input already gets -framerate {fps}
        # (see the input-building loops below), so its frames already
        # arrive at the target rate. Do not add a redundant `fps=` filter
        # back in "for safety" — an earlier version had one, and it caused
        # a reproducible xfade stall on a real project (traced to the
        # extra rate-conversion pass interfering with xfade's own frame
        # sync between two `-loop`ed, non-frame-aligned `-t` inputs).
        filt = f"[{i}:v]{vf},format=yuv420p"
        if tail_fade and i == len(clips) - 1 and c.fade_out > 0:
            fade_st = max(c.duration - c.fade_out, 0.0)
            filt += f",fade=t=out:st={fade_st:.6f}:d={c.fade_out:.6f}:color={background_color}"
        filter_parts.append(f"{filt}[v{i}]")

    running_label = "v0"
    for i in range(len(clips) - 1):
        a, b = clips[i], clips[i + 1]
        overlap = a.end - b.start
        offset = b.start - t0
        duration = max(overlap, MIN_XFADE)
        out_label = f"x{i}"
        filter_parts.append(
            f"[{running_label}][v{i+1}]xfade=transition=fade:"
            f"duration={duration:.6f}:offset={offset:.6f}[{out_label}]"
        )
        running_label = out_label

    final_label = running_label if len(clips) > 1 else "v0"
    local_duration = clips[-1].end - t0
    return filter_parts, final_label, local_duration


def _audio_filters(project: Project, video_input_count: int) -> tuple[list[str], str | None, list[str]]:
    """Build the -i args and filters for mixing project.audio_tracks down
    to a single, apad-ed [apadded] label (or None if there's no audio).
    Shared by the single-pass and large-project (final splice) paths.
    Returns (extra_input_args, audio_label, filter_parts).
    """
    if not project.audio_tracks:
        return [], None, []
    input_args = []
    filter_parts = []
    for t in project.audio_tracks:
        input_args += ["-i", t.path]
    amix_inputs = []
    for i, t in enumerate(project.audio_tracks):
        idx = video_input_count + i
        delay_ms = max(0, int(t.start * 1000))
        filter_parts.append(f"[{idx}:a]volume={t.volume},adelay={delay_ms}|{delay_ms}[a{i}]")
        amix_inputs.append(f"[a{i}]")
    if len(amix_inputs) > 1:
        filter_parts.append(f"{''.join(amix_inputs)}amix=inputs={len(amix_inputs)}:normalize=0[amix]")
        audio_label = "amix"
    else:
        audio_label = "a0"
    # Pad with silence in case the audio track(s) are shorter than the
    # slideshow — apad with no explicit duration pads indefinitely, so
    # it's the final -t cap that actually determines where it stops.
    filter_parts.append(f"[{audio_label}]apad[apadded]")
    return input_args, "apadded", filter_parts


def build_ffmpeg_command(project: Project, output_path: str) -> list[str]:
    """Single-pass render: the whole project's xfade chain as one ffmpeg
    command. Only used when the project has BATCH_SIZE images or fewer —
    see _render_large() for larger projects.
    """
    problems = project.validate()
    if problems:
        raise ValueError("Project failed validation:\n" + "\n".join(problems))

    w, h = project.resolution
    fps = project.fps
    clips: list[Clip] = sorted(project.rendered_clips(), key=lambda c: c.start)

    filter_parts, final_video_label, local_duration = _clip_chain_filters(
        clips, w, h, fps, project.background_color, tail_fade=True,
    )

    # -framerate matches the project's fps at the input itself (ffmpeg's
    # image2 demuxer otherwise defaults every looped still image to 25fps,
    # visible in its own logging as "25 fps, 25 tbr, 25 tbn").
    #
    # Every input's own `-t` is the *whole chain's* length (plus a margin),
    # not just that image's own on-screen span — keeps every input alive
    # for as long as the graph could possibly still need it. Do not shrink
    # this to each clip's own duration (a real project reproducibly stalled
    # once an input hit its own EOF while xfade still needed synced frames
    # from it) and do not remove `-t` altogether either (an unbounded loop
    # avoided that stall but silently froze content on long chains — right
    # total duration, wrong picture, which no duration check would catch).
    input_t = local_duration + 2.0
    cmd = ["ffmpeg", "-y"]
    for c in clips:
        cmd += ["-loop", "1", "-framerate", str(fps), "-t", f"{input_t:.6f}", "-i", c.image]

    # `-t` below only *caps* the output; it doesn't pad short content up to
    # that length. Each xfade transition can shave a fraction of a frame off
    # the synthesized video versus the mathematically intended duration
    # (frame-quantization, most noticeable with many hard cuts at low fps),
    # so pad with a few extra seconds of cloned last-frame before the final
    # trim guarantees we always hit the exact requested duration rather than
    # occasionally coming up short.
    filter_parts.append(f"[{final_video_label}]tpad=stop_mode=clone:stop_duration=5[vpad]")
    final_video_label = "vpad"

    total_duration = project.duration
    audio_input_args, audio_label, audio_filters = _audio_filters(project, video_input_count=len(clips))
    cmd += audio_input_args
    filter_parts += audio_filters

    filter_complex = ";".join(filter_parts)
    cmd += ["-filter_complex", filter_complex, "-map", f"[{final_video_label}]"]
    if audio_label:
        cmd += ["-map", f"[{audio_label}]"]
    cmd += ["-t", f"{total_duration:.6f}", "-r", str(fps), "-pix_fmt", "yuv420p"]
    if audio_label:
        cmd += ["-c:a", "aac"]
    cmd += ["-c:v", "libx264", output_path]
    return cmd


def _split_into_batches(clips: list[Clip], batch_size: int) -> list[tuple[list[Clip], int]]:
    """Split `clips` into overlapping runs of at most `batch_size` clips
    each. Every run after the first repeats its predecessor's last clip as
    its own first clip — so the crossfade between two runs is always fully
    captured inside one ffmpeg invocation, never split across the boundary
    between two separate rendered files (which ffmpeg's xfade filter has
    no way to do).

    Returns a list of (run_clips, exclusive_end_local_idx) pairs.
    exclusive_end_local_idx is the index *within run_clips* of the last
    clip this run "owns" — for every run but the last, that's the clip
    that becomes the next run's shared leading clip, and it's also the
    clip _splice_batches() uses to compute where to trim this run's output
    on the way out.
    """
    n = len(clips)
    if n <= batch_size:
        return [(clips, n - 1)]
    batches = []
    start = 0
    while start < n:
        end = min(start + batch_size, n)
        batch = clips[start:end]
        batches.append((batch, len(batch) - 1))
        if end >= n:
            break
        start = end - 1  # next run repeats clips[end - 1] as its own first clip
    return batches


def _render_batch_video(
    run_clips: list[Clip], resolution: tuple[int, int], fps: int, background_color: str,
    is_final_run: bool, out_path: Path, dry_run: bool,
) -> float:
    """Render one batch's own video-only segment (no audio — that's mixed
    in once, at the very end, against the fully-stitched video). Returns
    the segment's own natural duration in its local time.
    """
    w, h = resolution
    filter_parts, final_label, local_duration = _clip_chain_filters(
        run_clips, w, h, fps, background_color, tail_fade=is_final_run,
    )
    # See build_ffmpeg_command()'s comment on input_t: every input gets the
    # whole batch's own length (plus margin) as its `-t`, not just its own
    # on-screen span — keeps it alive for as long as the graph could need
    # it without ever being a truly unbounded loop.
    input_t = local_duration + 2.0
    cmd = ["ffmpeg", "-y"]
    for c in run_clips:
        cmd += ["-loop", "1", "-framerate", str(fps), "-t", f"{input_t:.6f}", "-i", c.image]
    filter_complex = ";".join(filter_parts)
    cmd += [
        "-filter_complex", filter_complex, "-map", f"[{final_label}]",
        "-t", f"{local_duration:.6f}", "-r", str(fps), "-pix_fmt", "yuv420p",
        "-c:v", "libx264", "-preset", "veryfast", str(out_path),
    ]
    if dry_run:
        print(" ".join(cmd))
    else:
        subprocess.run(cmd, check=True)
    return local_duration


def _splice_video_segments(
    segment_paths: list[Path], trims: list[tuple[float, float | None, float]],
    fps: int, out_path: Path, dry_run: bool,
) -> None:
    """Trim each of segment_paths to its own (trim_start, trim_end_or_None)
    range in its own local time (trim_end=None means "to the end of that
    segment's own local_duration") and concat them, video-only, into a
    single file at out_path. Uses the concat *filter* (re-encoding) rather
    than stream-copy, since the trim points are generally not keyframe-
    aligned. trims is parallel to segment_paths: (trim_start, trim_end,
    local_duration) per segment.
    """
    cmd = ["ffmpeg", "-y"]
    for p in segment_paths:
        cmd += ["-i", str(p)]
    filter_parts = []
    trimmed_labels = []
    for i, (trim_start, trim_end, local_duration) in enumerate(trims):
        end = local_duration if trim_end is None else trim_end
        filter_parts.append(f"[{i}:v]trim=start={trim_start:.6f}:end={end:.6f},setpts=PTS-STARTPTS[s{i}]")
        trimmed_labels.append(f"[s{i}]")
    filter_parts.append(f"{''.join(trimmed_labels)}concat=n={len(trims)}:v=1:a=0[vout]")
    filter_complex = ";".join(filter_parts)
    cmd += [
        "-filter_complex", filter_complex, "-map", "[vout]",
        "-r", str(fps), "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "veryfast", str(out_path),
    ]
    if dry_run:
        print(" ".join(cmd))
    else:
        subprocess.run(cmd, check=True)


def _render_segment_robust(
    clips: list[Clip], resolution: tuple[int, int], fps: int, background_color: str,
    tail_fade: bool, out_path: Path, dry_run: bool, tmp_path: Path,
) -> float:
    """Render `clips` (a contiguous run, in local time starting at
    clips[0].start) into a single video-only file at out_path, verifying
    the result's actual duration via ffprobe the same way _render_large
    does for a top-level batch.

    Retrying the identical command can't out-run a *deterministic*
    failure (as opposed to the transient ones MAX_BATCH_ATTEMPTS alone
    already handles — see its comment), so a batch that's still wrong
    after MAX_BATCH_ATTEMPTS tries at its current size gets bisected
    instead: split into two overlapping halves (same shared-clip trick
    _split_into_batches uses at the top level), each rendered (and, if
    needed, further bisected) independently, then spliced back together.
    This either sidesteps whatever made the larger graph fail, or — if
    the problem is small enough to survive bisection all the way down to
    a single pair of clips — narrows the failure to the exact two images
    responsible instead of an entire batch, which is far more useful to
    report. This is a general-purpose fallback, kept even though the
    specific bug that originally motivated it (see build_ffmpeg_command's
    comment on input_t) is now understood and fixed at the source.
    """
    expected_duration = None
    actual_duration = None
    for attempt in range(1, MAX_BATCH_ATTEMPTS + 1):
        expected_duration = _render_batch_video(
            clips, resolution, fps, background_color, tail_fade, out_path, dry_run,
        )
        if dry_run:
            return expected_duration
        actual_duration = _probe_duration(out_path)
        if abs(actual_duration - expected_duration) <= BATCH_DURATION_TOLERANCE:
            return expected_duration
        if attempt < MAX_BATCH_ATTEMPTS:
            print(
                f"warning: segment {out_path.name} ({len(clips)} images) rendered "
                f"{actual_duration:.2f}s but expected {expected_duration:.2f}s "
                f"(attempt {attempt}/{MAX_BATCH_ATTEMPTS}) -- retrying", file=sys.stderr,
            )
            time.sleep(1)

    if len(clips) <= 2:
        raise RuntimeError(
            f"The pair of images {clips[0].image!r} -> {clips[-1].image!r} repeatedly rendered "
            f"the wrong length even alone: got {actual_duration:.2f}s, expected "
            f"{expected_duration:.2f}s, after {MAX_BATCH_ATTEMPTS} attempts. This is the smallest "
            f"possible reproduction (a single crossfade) — one of these two images or the "
            f"transition between them is triggering a genuine ffmpeg problem on this machine, "
            f"not just a large-batch issue."
        )

    print(
        f"warning: segment {out_path.name} ({len(clips)} images) still wrong after "
        f"{MAX_BATCH_ATTEMPTS} attempts -- splitting into two smaller passes and retrying",
        file=sys.stderr,
    )
    half = -(-len(clips) // 2)  # ceil(len/2), so both halves are size >= 2
    sub_runs = _split_into_batches(clips, half)
    sub_paths = []
    sub_trims = []
    for si, (sub_clips, sub_excl_idx) in enumerate(sub_runs):
        is_last_sub = si == len(sub_runs) - 1
        sub_path = tmp_path / f"{out_path.stem}_sub{si}.mp4"
        sub_local_duration = _render_segment_robust(
            sub_clips, resolution, fps, background_color, tail_fade and is_last_sub,
            sub_path, dry_run, tmp_path,
        )
        sub_paths.append(sub_path)
        sub_t0 = sub_clips[0].start
        trim_start = 0.0 if si == 0 else sub_clips[0].duration / 2.0
        if is_last_sub:
            trim_end = None
        else:
            shared_clip = sub_clips[sub_excl_idx]
            trim_end = (shared_clip.start - sub_t0) + shared_clip.duration / 2.0
        sub_trims.append((trim_start, trim_end, sub_local_duration))

    _splice_video_segments(sub_paths, sub_trims, fps, out_path, dry_run)
    return clips[-1].end - clips[0].start


def _render_large(project: Project, output_path: str, dry_run: bool, batch_size: int = BATCH_SIZE) -> None:
    """Render a project with more than batch_size images by splitting its
    xfade chain into batches, rendering each batch to its own small,
    bounded-memory video segment, then trimming and concatenating those
    segments back together (plus mixing in the audio) in one final pass.

    Splicing two adjacent batches back together relies on one property of
    a completed crossfade: once a transition finishes, both the "outgoing"
    and "incoming" ends of it show 100% of the same clip's own footage, no
    fade actively happening — so it doesn't matter whether a given instant
    comes from the run that rendered that clip's *incoming* transition or
    the run that rendered its *outgoing* one, the frames are identical.
    The trim point used on both sides is that shared clip's own on-screen
    midpoint — always safely inside that "settled, nothing fading" zone
    for any normal fade configuration — so the two segments splice back
    together with no visible seam.
    """
    w, h = project.resolution
    fps = project.fps
    clips: list[Clip] = sorted(project.rendered_clips(), key=lambda c: c.start)
    runs = _split_into_batches(clips, batch_size)

    with tempfile.TemporaryDirectory(prefix="slideshow_batches_") as tmp:
        tmp_path = Path(tmp)
        segment_paths = []
        trims = []  # (trim_start_local, trim_end_local_or_None) per segment

        for run_idx, (run_clips, exclusive_end_local_idx) in enumerate(runs):
            is_final_run = run_idx == len(runs) - 1
            seg_path = tmp_path / f"batch_{run_idx:04d}.mp4"

            local_duration = _render_segment_robust(
                run_clips, (w, h), fps, project.background_color, is_final_run,
                seg_path, dry_run, tmp_path,
            )
            segment_paths.append(seg_path)

            run_t0 = run_clips[0].start
            trim_start = 0.0 if run_idx == 0 else run_clips[0].duration / 2.0
            if is_final_run:
                trim_end = None  # use the whole rest of this segment
            else:
                shared_clip = run_clips[exclusive_end_local_idx]
                trim_end = (shared_clip.start - run_t0) + shared_clip.duration / 2.0
            trims.append((trim_start, trim_end, local_duration))

        # Final pass: trim each segment to its splice range, concat them
        # (via the concat *filter*, which re-encodes rather than requiring
        # keyframe-aligned stream copying — the trims above land at
        # arbitrary, non-keyframe-aligned times), then mix in the audio
        # and pad/trim to the project's exact duration, same as the
        # single-pass path.
        cmd = ["ffmpeg", "-y"]
        for seg_path in segment_paths:
            cmd += ["-i", str(seg_path)]

        filter_parts = []
        trimmed_labels = []
        for i, (trim_start, trim_end, local_duration) in enumerate(trims):
            end = local_duration if trim_end is None else trim_end
            filter_parts.append(
                f"[{i}:v]trim=start={trim_start:.6f}:end={end:.6f},setpts=PTS-STARTPTS[s{i}]"
            )
            trimmed_labels.append(f"[s{i}]")
        filter_parts.append(f"{''.join(trimmed_labels)}concat=n={len(trims)}:v=1:a=0[vcat]")
        filter_parts.append("[vcat]tpad=stop_mode=clone:stop_duration=5[vpad]")
        final_video_label = "vpad"

        total_duration = project.duration
        audio_input_args, audio_label, audio_filters = _audio_filters(
            project, video_input_count=len(segment_paths),
        )
        cmd += audio_input_args
        filter_parts += audio_filters

        filter_complex = ";".join(filter_parts)
        cmd += ["-filter_complex", filter_complex, "-map", f"[{final_video_label}]"]
        if audio_label:
            cmd += ["-map", f"[{audio_label}]"]
        cmd += ["-t", f"{total_duration:.6f}", "-r", str(fps), "-pix_fmt", "yuv420p"]
        if audio_label:
            cmd += ["-c:a", "aac"]
        cmd += ["-c:v", "libx264", str(output_path)]

        if dry_run:
            print(" ".join(cmd))
            return
        subprocess.run(cmd, check=True)


def render(
    project_path: str,
    output_path: str,
    dry_run: bool = False,
    titles_config_path: str | None = None,
    batch_size: int = BATCH_SIZE,
) -> None:
    project = Project.load(project_path)
    problems = project.validate()
    if problems:
        raise ValueError("Project failed validation:\n" + "\n".join(problems))
    num_clips = len(project.rendered_clips())

    def _render_slideshow(out_path: str) -> None:
        if num_clips > batch_size:
            _render_large(project, out_path, dry_run, batch_size=batch_size)
        else:
            cmd = build_ffmpeg_command(project, out_path)
            if dry_run:
                print(" ".join(cmd))
                return
            subprocess.run(cmd, check=True)

    if not titles_config_path:
        _render_slideshow(output_path)
        return

    # Titles requested: needs an actual rendered slideshow to probe —
    # add_intro_outro() reads the real file's width/height/fps/audio-
    # sample-rate off of it via ffprobe, rather than us trying to
    # re-derive those (mostly-but-not-entirely predictable from the
    # Project itself; audio sample rate in particular depends on how
    # ffmpeg's own amix/aac encoding actually came out). So this always
    # needs two passes: render the slideshow to a temp file, then wrap it.
    titles_path = Path(titles_config_path).resolve()
    if not titles_path.exists():
        raise FileNotFoundError(f"Titles config not found: {titles_path}")
    config = json.loads(titles_path.read_text())
    config_dir = titles_path.parent
    # Default to 2.0s, matching add_intro_outro()'s (and the standalone
    # intro_outro.py CLI's) own default — not 0.0. A titles config that
    # doesn't mention these keys at all should still get the same gentle
    # fade-from-black the main video always got; set them to 0 explicitly
    # in the config if a hard cut is actually wanted instead.
    video_fade_in = float(config.get("video_fade_in", 2.0))
    video_fade_out = float(config.get("video_fade_out", 2.0))

    with tempfile.TemporaryDirectory(prefix="slideshow_render_") as tmp:
        slideshow_path = Path(tmp) / "slideshow.mp4"
        _render_slideshow(str(slideshow_path))
        if dry_run:
            print(
                f"# then: wrap with titles from {titles_path} -> {output_path}\n"
                "# (that step needs an actual rendered file to probe, so it's not "
                "previewable here — nothing was rendered.)"
            )
            return
        add_intro_outro(
            slideshow_path, Path(output_path), config, config_dir,
            fade_in=video_fade_in, fade_out=video_fade_out,
        )


def main():
    ap = argparse.ArgumentParser(description="Render a slideshow project JSON to video.")
    ap.add_argument("project_json")
    ap.add_argument("output_video")
    ap.add_argument(
        "--titles", "-t",
        help="Path to a separate intro/outro titles JSON config. Adds that render pass if given "
             "(otherwise renders the slideshow alone).",
    )
    ap.add_argument("--dry-run", action="store_true", help="Print the ffmpeg command instead of running it.")
    ap.add_argument(
        "--batch-size", type=int, default=BATCH_SIZE,
        help=f"Max images per ffmpeg xfade chain for projects that need to be split into "
             f"batches (see the BATCH_SIZE comment in this file). Default {BATCH_SIZE}; lower "
             f"it if a large render fails or produces wrong-looking output, at the cost of a "
             f"slower render (more, smaller batches).",
    )
    args = ap.parse_args()
    render(
        args.project_json, args.output_video, dry_run=args.dry_run,
        titles_config_path=args.titles, batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
