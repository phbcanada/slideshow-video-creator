#!/usr/bin/env python3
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

"""
intro_outro.py

Wrap a video with title-card intro and outro segments, driven by a JSON
config. Originally a standalone tool (add_intro_outro.py); folded in here
so render.py can call it directly as the last step of a slideshow render,
using the *same* project JSON file for the "intro"/"outro" sections (see
models.py's Project.intro / Project.outro / Project.video_fade_in /
Project.video_fade_out).

Still fully usable standalone — `add_intro_outro()` is the reusable piece;
main() is just a thin CLI wrapper around it, unchanged in spirit from the
original script.

Implementation notes (why it's built this way):
  - No moviepy. moviepy 2.0 renamed a large chunk of its API (set_duration ->
    with_duration, fadein/fadeout moved into an effects system, etc.), which
    is the likely source of the errors in the last project. This script
    shells out to ffmpeg directly instead, whose CLI filters have very
    stable, long-lived syntax.
  - Text is NOT rendered with ffmpeg's `drawtext` filter, because drawtext
    requires ffmpeg to have been compiled with optional libfreetype/
    libfontconfig support -- plenty of ffmpeg builds (some Windows builds,
    minimal Linux packages) omit it, which throws "No such filter: drawtext".
    Instead, each slide's title/subtitle is rendered to a transparent PNG
    with Pillow (a stable, pure-Python dependency), and ffmpeg composites it
    onto the background with the `overlay` filter, which is present in every
    ffmpeg build.

Requires: ffmpeg/ffprobe on PATH, and the Pillow package (`pip install
pillow`). matplotlib is only needed if a slide uses "font_name" (family-name
lookup) instead of a direct "font_file" path.

Standalone usage:
    python3 intro_outro.py input.mp4 output.mp4 --config config.json \
        [--fade-in 2.0] [--fade-out 2.0]

    input / output are mandatory positional arguments. --fade-in / --fade-out
    control how the main video itself fades in from black at its start and
    fades out to black at its end (both default to 2.0s); set to 0 to force
    a hard cut instead. --config is optional -- omit it to just apply the
    fades to the video with no title cards.

Config format -- only needed for intro/outro title cards; video
input/output/fades are CLI arguments (or, from render.py, function
arguments) rather than part of this config:
{
  "intro": [
    {
      "title": "Family Photographs, 1962-1978",
      "subtitle": "A collection from the Breslin archive",
      "background": "intro_bg.jpg",   // image path, or a color like "black" / "#1a1a1a"
      "duration": 5.0,
      "fade_in": 1.0,
      "fade_out": 1.0,
      "font_name": "Georgia",              // optional, matched against installed
                                            // system fonts via matplotlib
      "font_weight": "bold",               // optional, used with font_name
      "font_style": "normal",              // optional, used with font_name
      "font_file": "/path/to/font.ttf",   // optional, takes priority over font_name;
                                           // auto-detected if both are omitted
      "font_size": 64,
      "font_color": "white",
      "subtitle_font_size": 32,
      "subtitle_font_color": "white"
    }
  ],
  "outro": [ { "...": "same fields as above" } ]
}

`intro` and `outro` are each lists, so you can stack multiple title cards
(e.g. a credits card after a thank-you card) without changing the schema.
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

try:
    from PIL import Image, ImageDraw, ImageFont, ImageColor
except ImportError:
    Image = None  # handled with a clear error message before use

DEFAULT_FONT_FILE_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "C:\\Windows\\Fonts\\arialbd.ttf",
    "C:\\Windows\\Fonts\\arial.ttf",
]

DEFAULTS = {
    "font_size": 64,
    "font_color": "white",
    "subtitle_font_size": 34,
    "subtitle_font_color": "white",
    "background": "black",
    "duration": 4.0,
    "fade_in": 1.0,
    "fade_out": 1.0,
}


def die(msg):
    print(f"Error: {msg}", file=sys.stderr)
    sys.exit(1)


def run(cmd, capture=True):
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        die(f"command failed:\n{' '.join(cmd)}\n\n{proc.stderr[-4000:]}")
    return proc.stdout if capture else None


def ffprobe_info(path):
    out = run(
        [
            "ffprobe", "-v", "error", "-print_format", "json",
            "-show_format", "-show_streams", str(path),
        ]
    )
    data = json.loads(out)
    v_stream = next((s for s in data["streams"] if s["codec_type"] == "video"), None)
    a_stream = next((s for s in data["streams"] if s["codec_type"] == "audio"), None)
    if v_stream is None:
        die(f"No video stream found in {path}")

    fps = v_stream.get("avg_frame_rate") or "0/0"
    if fps in ("0/0", None):
        fps = v_stream.get("r_frame_rate") or "30/1"
    try:
        if float(Fraction(fps)) <= 0:
            fps = "30/1"
    except Exception:
        fps = "30/1"

    duration = 0.0
    try:
        duration = float(data.get("format", {}).get("duration") or v_stream.get("duration") or 0.0)
    except (TypeError, ValueError):
        duration = 0.0

    return {
        "width": int(v_stream["width"]),
        "height": int(v_stream["height"]),
        "fps": fps,
        "has_audio": a_stream is not None,
        "sample_rate": int(a_stream["sample_rate"]) if a_stream else 44100,
        "duration": duration,
    }


def resolve_font_via_name(name, weight, style):
    """Look up an installed system font by family name via matplotlib's
    font_manager, which indexes system font directories on Windows/macOS/
    Linux and does family-name matching -- the same mechanism used in the
    earlier matplotlib-based project.
    """
    try:
        from matplotlib import font_manager
    except ImportError:
        die(
            f'font_name="{name}" requires the matplotlib package for font lookup. '
            'Install it with: pip install matplotlib  (or set "font_file" to a '
            "direct .ttf/.otf path instead)."
        )

    prop = font_manager.FontProperties(family=name, weight=weight, style=style)
    try:
        return font_manager.findfont(prop, fallback_to_default=False)
    except ValueError:
        import difflib
        installed = sorted({f.name for f in font_manager.fontManager.ttflist})
        suggestions = difflib.get_close_matches(name, installed, n=5)
        hint = f" Close matches: {', '.join(suggestions)}." if suggestions else ""
        die(
            f'font_name "{name}" not found among installed fonts.{hint} '
            "Run with --list-fonts to see every installed family name."
        )


def resolve_font_file(slide, config_dir):
    font_file = slide.get("font_file")
    if font_file:
        p = Path(font_file)
        if not p.is_absolute():
            p = config_dir / font_file
        if not p.exists():
            die(f"font_file not found: {p}")
        return str(p)

    font_name = slide.get("font_name")
    if font_name:
        return resolve_font_via_name(
            font_name,
            slide.get("font_weight", "bold").lower(),
            slide.get("font_style", "normal").lower(),
        )

    for candidate in DEFAULT_FONT_FILE_CANDIDATES:
        if Path(candidate).exists():
            return candidate
    die(
        'No usable font file found automatically. Set "font_name" (e.g. '
        '"Georgia") or "font_file" (a direct .ttf/.otf path) in the JSON config.'
    )


def resolve_background(bg_value, config_dir):
    """Returns ('color', spec) or ('image', path)."""
    if not bg_value:
        return "color", DEFAULTS["background"]
    p = Path(bg_value)
    if not p.is_absolute():
        p = config_dir / bg_value
    if p.exists() and p.is_file():
        return "image", str(p)
    return "color", bg_value


def parse_color_rgba(spec):
    try:
        rgb = ImageColor.getrgb(spec)
    except ValueError:
        die(f"Unrecognized color: {spec!r} (use a name like 'white' or a hex code like '#ffcc00')")
    return rgb if len(rgb) == 4 else rgb + (255,)


def render_text_overlay(slide, w, h, font_path, tmp_dir, kind, index):
    """Render title/subtitle to a transparent PNG the size of the frame."""
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    title = (slide.get("title") or "").strip()
    subtitle = (slide.get("subtitle") or "").strip()

    if title and subtitle:
        title_y, subtitle_y = h * 0.42, h * 0.58
    else:
        title_y = subtitle_y = h * 0.5

    if title:
        font = ImageFont.truetype(font_path, int(slide.get("font_size", DEFAULTS["font_size"])))
        draw.text(
            (w / 2, title_y), title, font=font,
            fill=parse_color_rgba(slide.get("font_color", DEFAULTS["font_color"])),
            anchor="mm", align="center",
        )

    if subtitle:
        font = ImageFont.truetype(font_path, int(slide.get("subtitle_font_size", DEFAULTS["subtitle_font_size"])))
        draw.text(
            (w / 2, subtitle_y), subtitle, font=font,
            fill=parse_color_rgba(slide.get("subtitle_font_color", DEFAULTS["subtitle_font_color"])),
            anchor="mm", align="center",
        )

    path = tmp_dir / f"{kind}_{index}_overlay.png"
    img.save(path)
    return path


def build_slide(slide, index, kind, video_info, config_dir, tmp_dir):
    """Build the ffmpeg input args + video filter chain for one title-card slide.

    Returns (background_input_args, overlay_png_path, filter_chain_str, duration).
    """
    duration = float(slide.get("duration", DEFAULTS["duration"]))
    fade_in = float(slide.get("fade_in", DEFAULTS["fade_in"]))
    fade_out = float(slide.get("fade_out", DEFAULTS["fade_out"]))
    if duration <= 0:
        die(f"{kind} slide {index}: duration must be > 0")
    if fade_in + fade_out > duration:
        die(
            f"{kind} slide {index}: fade_in + fade_out ({fade_in + fade_out}s) "
            f"exceeds duration ({duration}s)"
        )

    w, h, fps = video_info["width"], video_info["height"], video_info["fps"]
    bg_type, bg_spec = resolve_background(slide.get("background"), config_dir)

    if bg_type == "color":
        bg_input_args = ["-f", "lavfi", "-t", str(duration), "-i", f"color=c={bg_spec}:s={w}x{h}:r={fps}"]
        bg_pre_filters = "format=yuv420p"
    else:
        bg_input_args = ["-loop", "1", "-t", str(duration), "-i", bg_spec]
        bg_pre_filters = (
            f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
            f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,fps={fps},format=yuv420p"
        )

    font_path = resolve_font_file(slide, config_dir)
    overlay_path = render_text_overlay(slide, w, h, font_path, tmp_dir, kind, index)

    fade_out_start = max(duration - fade_out, 0)
    fade_str = ""
    if fade_in > 0:
        fade_str += f",fade=t=in:st=0:d={fade_in}"
    if fade_out > 0:
        fade_str += f",fade=t=out:st={fade_out_start}:d={fade_out}"

    return bg_input_args, overlay_path, bg_pre_filters, fade_str, duration


def add_intro_outro(
    input_path: Path,
    output_path: Path,
    config: dict,
    config_dir: Path,
    fade_in: float = 2.0,
    fade_out: float = 2.0,
    dry_run: bool = False,
) -> None:
    """Wrap `input_path` with the intro/outro title cards described by
    `config` (a dict with optional "intro"/"outro" lists — see the module
    docstring for the slide schema), writing the result to `output_path`.
    `fade_in`/`fade_out` are the *main video's own* fade from/to black
    (independent of any per-slide fades on the title cards themselves); set
    either to 0 for a hard cut there instead.

    `config_dir` is what relative "background"/"font_file" paths inside a
    slide are resolved against — the project JSON's own directory, when
    called from render.py.

    This is the reusable core of what used to be add_intro_outro.py's
    main(): everything from argument validation through building and
    running the ffmpeg command. Raises via die() (SystemExit) on any
    problem, same as the standalone script — callers (render.py included)
    don't need special exception handling for that, since an uncaught
    SystemExit already propagates as a normal nonzero-exit-code failure,
    the same way any other render.py error does.
    """
    if Image is None:
        die("The Pillow package is required. Install it with: pip install pillow")
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            die(f"{tool} not found on PATH. Install ffmpeg first (e.g. brew install ffmpeg).")

    input_path = Path(input_path)
    if not input_path.exists():
        die(f"Source video not found: {input_path}")
    output_path = Path(output_path)

    video_info = ffprobe_info(input_path)
    has_audio = video_info["has_audio"]
    sample_rate = video_info["sample_rate"]
    fps = video_info["fps"]

    intro_slides = config.get("intro") or []
    outro_slides = config.get("outro") or []

    with tempfile.TemporaryDirectory(prefix="intro_outro_") as tmp:
        tmp_dir = Path(tmp)
        input_args_all = []
        video_chains, audio_chains = [], []
        next_input_idx = 0
        seg = 0

        def add_input(args):
            nonlocal next_input_idx
            input_args_all.extend(args)
            i = next_input_idx
            next_input_idx += 1
            return i

        def add_silent_audio(duration):
            return add_input(["-f", "lavfi", "-t", str(duration), "-i", f"anullsrc=r={sample_rate}:cl=stereo"])

        def emit_slide_segment(slide, index, kind):
            nonlocal seg
            bg_args, overlay_path, bg_pre_filters, fade_str, duration = build_slide(
                slide, index, kind, video_info, config_dir, tmp_dir
            )
            bg_idx = add_input(bg_args)
            fg_idx = add_input(["-loop", "1", "-t", str(duration), "-i", str(overlay_path)])
            video_chains.append(
                f"[{bg_idx}:v]{bg_pre_filters}[bg{seg}];"
                f"[{fg_idx}:v]format=rgba,fps={fps}[fg{seg}];"
                f"[bg{seg}][fg{seg}]overlay=format=auto{fade_str},format=yuv420p[v{seg}]"
            )
            if has_audio:
                a_idx = add_silent_audio(duration)
                audio_chains.append(
                    f"[{a_idx}:a]aformat=sample_fmts=fltp:sample_rates={sample_rate}:channel_layouts=stereo[a{seg}]"
                )
            seg += 1

        for i, slide in enumerate(intro_slides):
            emit_slide_segment(slide, i, "intro")

        # main source video segment
        main_duration = video_info["duration"]
        video_fade_in = fade_in
        video_fade_out = fade_out
        if main_duration > 0 and video_fade_in + video_fade_out > main_duration:
            die(
                f'video fade_in + fade_out ({video_fade_in + video_fade_out}s) '
                f"exceeds source video duration ({main_duration}s)"
            )

        v_fade_str = ""
        a_fade_str = ""
        if video_fade_in > 0:
            v_fade_str += f",fade=t=in:st=0:d={video_fade_in}"
            a_fade_str += f",afade=t=in:st=0:d={video_fade_in}"
        if video_fade_out > 0 and main_duration > 0:
            st_out = max(main_duration - video_fade_out, 0)
            v_fade_str += f",fade=t=out:st={st_out}:d={video_fade_out}"
            a_fade_str += f",afade=t=out:st={st_out}:d={video_fade_out}"

        src_idx = add_input(["-i", str(input_path)])
        video_chains.append(f"[{src_idx}:v]format=yuv420p,fps={fps}{v_fade_str}[v{seg}]")
        if has_audio:
            audio_chains.append(
                f"[{src_idx}:a]aformat=sample_fmts=fltp:sample_rates={sample_rate}:"
                f"channel_layouts=stereo{a_fade_str}[a{seg}]"
            )
        seg += 1

        for i, slide in enumerate(outro_slides):
            emit_slide_segment(slide, i, "outro")

        if seg == 0:
            die("Nothing to do: no intro/outro slides and no source video segment produced.")

        if has_audio:
            concat_inputs = "".join(f"[v{s}][a{s}]" for s in range(seg))
            concat_filter = f"{concat_inputs}concat=n={seg}:v=1:a=1[outv][outa]"
        else:
            concat_inputs = "".join(f"[v{s}]" for s in range(seg))
            concat_filter = f"{concat_inputs}concat=n={seg}:v=1:a=0[outv]"

        filter_complex = ";".join(video_chains + audio_chains + [concat_filter])

        cmd = ["ffmpeg", "-y"] + input_args_all + ["-filter_complex", filter_complex, "-map", "[outv]"]
        if has_audio:
            cmd += ["-map", "[outa]"]
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium"]
        if has_audio:
            cmd += ["-c:a", "aac", "-b:a", "192k"]
        cmd += ["-movflags", "+faststart", str(output_path)]

        print("Running:\n" + " ".join(cmd) + "\n")
        if dry_run:
            return
        run(cmd, capture=True)

    print(f"Done. Wrote {output_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", nargs="?", help="Path to the source video file")
    ap.add_argument("output", nargs="?", help="Path to write the final video file")
    ap.add_argument("--config", "-c", help="Path to JSON config file defining intro/outro slides (optional)")
    ap.add_argument(
        "--fade-in", type=float, default=2.0,
        help="Seconds to fade the main video in from black at its start (default: 2.0)",
    )
    ap.add_argument(
        "--fade-out", type=float, default=2.0,
        help="Seconds to fade the main video out to black at its end (default: 2.0)",
    )
    ap.add_argument("--dry-run", action="store_true", help="Print the ffmpeg command without running it")
    ap.add_argument(
        "--list-fonts", action="store_true",
        help="List installed font family names usable as \"font_name\" (requires matplotlib) and exit",
    )
    args = ap.parse_args()

    if args.list_fonts:
        try:
            from matplotlib import font_manager
        except ImportError:
            die("Listing fonts requires matplotlib. Install it with: pip install matplotlib")
        for name in sorted({f.name for f in font_manager.fontManager.ttflist}):
            print(name)
        return

    if not args.input or not args.output:
        ap.error("input and output are required (unless using --list-fonts)")

    source_path = Path(args.input).resolve()
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = Path.cwd() / output_path

    if args.config:
        config_path = Path(args.config).resolve()
        if not config_path.exists():
            die(f"Config file not found: {config_path}")
        config_dir = config_path.parent
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            die(f"Invalid JSON in {config_path}: {e}")
    else:
        config_dir = Path.cwd()
        config = {}

    add_intro_outro(
        source_path, output_path, config, config_dir,
        fade_in=args.fade_in, fade_out=args.fade_out, dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
