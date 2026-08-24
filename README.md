# Slideshow Editor

A desktop app for turning a folder of photos and a music track into an MP4
slideshow: arrange images along an audio waveform, crossfade between them,
and render the result with ffmpeg. Built with PySide6 and pyqtgraph.

## Features

- **Waveform timeline.** Images are laid out against the audio track's
  actual amplitude envelope, so it's easy to time cuts to the music.
- **Crossfades, per image.** Every image owns its own exit marker — drag it
  to change when it cuts to the next image, and set its fade duration
  numerically (0 for a hard cut). The last image's marker fades out to a
  background color instead of into a next image.
- **Reorderable thumbnail strip** for quickly changing image order, with
  drag-and-drop.
- **Enable/disable images** without deleting them — a disabled image is
  skipped entirely at render time (as if it were removed), but stays in the
  project file so it can be re-enabled later without losing its original
  timing.
- **contain / cover / stretch** fit modes per image.
- **Live preview** with playback, seeking, and volume control, synced to
  the timeline.
- **Optional intro/outro title cards** — a separate render pass overlays
  title/subtitle slides (rendered with Pillow, not ffmpeg's `drawtext`, so
  it works on any ffmpeg build) before and after the slideshow, and fades
  the main video in/out from black.
- **Handles large projects.** Renders with more than a handful of images
  are automatically split into batches and stitched back together, so a
  135-photo slideshow doesn't exhaust memory or hit ffmpeg filtergraph
  limits the way one giant command would.

## Requirements

- Python 3.10+
- [ffmpeg and ffprobe](https://ffmpeg.org/) on your `PATH` (used for
  rendering, audio analysis, and probing media files — not bundled)
- Python packages: see `requirements.txt`
  ```
  pip install -r requirements.txt
  ```
  `Pillow` and `matplotlib` are only needed for the intro/outro title-card
  feature (`matplotlib` only if a slide uses `font_name` instead of a
  direct `font_file` path).

## Usage

### Editing

```
python app.py                  # start with an empty project
python app.py project.json     # open an existing project
```

From the app: **File → Open Images…** to add photos, **File → Open
Audio…** to add a music track, drag thumbnails to reorder, drag markers on
the timeline to adjust timing, and **File → Save** to write the project
JSON.

### Rendering

Rendering happens out-of-process via `render.py`, either from the app's
**Render** / **Render with Titles…** buttons, or directly from the
command line:

```
python render.py project.json output.mp4
python render.py project.json output.mp4 --titles titles.json
python render.py project.json output.mp4 --dry-run   # print the ffmpeg command instead of running it
```

`--titles` points at a separate JSON config describing intro/outro title
cards (kept out of the project file on purpose, so an ordinary render
never pays for the extra dependencies unless title cards are actually
used) — see the schema and example in `intro_outro.py`'s module
docstring.

## Project structure

| File | Purpose |
|---|---|
| `app.py` | GUI entry point |
| `models.py` | `Project` data model and JSON (de)serialization |
| `render.py` | Standalone ffmpeg-based renderer (no GUI dependency) |
| `intro_outro.py` | Intro/outro title-card wrapping pass, also usable standalone |
| `audio.py` | Audio duration probing + waveform envelope extraction |
| `widgets/main_window.py` | Main window: ties the thumbnail strip, timeline, and preview together |
| `widgets/timeline.py` | Waveform + transition-marker timeline widget |
| `widgets/thumbnails.py` | Reorderable thumbnail strip |

The project file is a plain JSON document (see `models.py` for the full
schema) — images, an audio track, resolution/fps, and one transition
marker per image. It's stable, hand-editable, and has nothing to do with
ffmpeg; `render.py` is the only place that translates it into an actual
ffmpeg command.

## License

Licensed under the GNU Lesser General Public License v3.0 (or, at your
option, any later version) — see the license header in each source file,
or the full text at <https://www.gnu.org/licenses/>.
