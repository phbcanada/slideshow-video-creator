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
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from models import Project, Clip

# ffmpeg's xfade filter requires a nonzero duration. A true hard cut (fade=0)
# gets floored to this instead — one or two frames, imperceptible as a
# crossfade but keeps every transition in the chain using the same filter.
# (Earlier this used `concat` for near-zero overlaps and `xfade` for real
# ones, chained together — but concat's output has a different internal
# timebase than xfade expects, so mixing them in one chain makes ffmpeg
# fail with "First input link main timebase ... do not match ... xfade
# timebase". Always using xfade sidesteps that entirely.)
MIN_XFADE = 0.05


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


def build_ffmpeg_command(project: Project, output_path: str) -> list[str]:
    problems = project.validate()
    if problems:
        raise ValueError("Project failed validation:\n" + "\n".join(problems))

    w, h = project.resolution
    fps = project.fps
    clips: list[Clip] = sorted(project.rendered_clips(), key=lambda c: c.start)
    t0 = clips[0].start

    cmd = ["ffmpeg", "-y"]
    filter_parts = []

    # image inputs
    for c in clips:
        cmd += ["-loop", "1", "-t", f"{c.duration:.6f}", "-i", c.image]

    for i, c in enumerate(clips):
        vf = _scale_pad_filter(w, h, c.fit, project.background_color)
        filter_parts.append(f"[{i}:v]{vf},fps={fps},format=yuv420p[v{i}]")

    # chain xfade transitions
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

    final_video_label = running_label if len(clips) > 1 else "v0"

    # `-t` below only *caps* the output; it doesn't pad short content up to
    # that length. Each xfade transition can shave a fraction of a frame off
    # the synthesized video versus the mathematically intended duration
    # (frame-quantization, most noticeable with many hard cuts at low fps),
    # so pad with a few extra seconds of cloned last-frame before the final
    # trim guarantees we always hit the exact requested duration rather than
    # occasionally coming up short.
    filter_parts.append(f"[{final_video_label}]tpad=stop_mode=clone:stop_duration=5[vpad]")
    final_video_label = "vpad"

    # audio: mix tracks (each delayed to its `start`), trimmed to project duration
    total_duration = project.duration
    audio_input_offset = len(clips)
    if project.audio_tracks:
        for t in project.audio_tracks:
            cmd += ["-i", t.path]
        amix_inputs = []
        for i, t in enumerate(project.audio_tracks):
            idx = audio_input_offset + i
            delay_ms = max(0, int(t.start * 1000))
            filter_parts.append(
                f"[{idx}:a]volume={t.volume},adelay={delay_ms}|{delay_ms}[a{i}]"
            )
            amix_inputs.append(f"[a{i}]")
        if len(amix_inputs) > 1:
            filter_parts.append(
                f"{''.join(amix_inputs)}amix=inputs={len(amix_inputs)}:normalize=0[amix]"
            )
            audio_label = "amix"
        else:
            audio_label = "a0"
        # Pad with silence in case the audio track(s) are shorter than the
        # slideshow (same reasoning as the video tpad above) — apad with no
        # explicit duration pads indefinitely, so it's the final -t cap that
        # actually determines where it stops.
        filter_parts.append(f"[{audio_label}]apad[apadded]")
        audio_label = "apadded"
    else:
        audio_label = None

    filter_complex = ";".join(filter_parts)
    cmd += ["-filter_complex", filter_complex, "-map", f"[{final_video_label}]"]
    if audio_label:
        cmd += ["-map", f"[{audio_label}]"]
    cmd += ["-t", f"{total_duration:.6f}", "-r", str(fps), "-pix_fmt", "yuv420p"]
    if audio_label:
        cmd += ["-c:a", "aac"]
    cmd += ["-c:v", "libx264", output_path]
    return cmd


def render(project_path: str, output_path: str, dry_run: bool = False) -> None:
    project = Project.load(project_path)
    cmd = build_ffmpeg_command(project, output_path)
    if dry_run:
        print(" ".join(cmd))
        return
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser(description="Render a slideshow project JSON to video.")
    ap.add_argument("project_json")
    ap.add_argument("output_video")
    ap.add_argument("--dry-run", action="store_true", help="Print the ffmpeg command instead of running it.")
    args = ap.parse_args()
    render(args.project_json, args.output_video, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
