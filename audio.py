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

"""Audio helpers: probe duration, extract an amplitude envelope for the
waveform display. Decoding goes through the ffmpeg CLI (already a hard
dependency for rendering) instead of pulling in pydub/librosa.
"""
from __future__ import annotations

import json
import subprocess
import numpy as np


def get_duration(path: str) -> float:
    """Duration in seconds via ffprobe."""
    out = subprocess.run(
        [
            "ffprobe", "-v", "error", "-print_format", "json",
            "-show_entries", "format=duration", path,
        ],
        capture_output=True, text=True, check=True,
    )
    return float(json.loads(out.stdout)["format"]["duration"])


def extract_envelope(path: str, num_points: int = 6000, sample_rate: int = 22050) -> np.ndarray:
    """Decode audio to mono PCM via ffmpeg and return a normalized (0..1)
    RMS envelope with `num_points` buckets spanning the whole file.
    """
    proc = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-i", path,
            "-f", "s16le", "-ac", "1", "-ar", str(sample_rate), "-",
        ],
        capture_output=True, check=True,
    )
    pcm = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    if pcm.size == 0:
        return np.zeros(num_points, dtype=np.float32)

    # Split into num_points chunks and take RMS of each.
    chunk_edges = np.linspace(0, pcm.size, num_points + 1).astype(np.int64)
    envelope = np.empty(num_points, dtype=np.float32)
    for i in range(num_points):
        chunk = pcm[chunk_edges[i]:chunk_edges[i + 1]]
        envelope[i] = np.sqrt(np.mean(chunk ** 2)) if chunk.size else 0.0

    peak = envelope.max()
    if peak > 0:
        envelope /= peak
    return envelope
