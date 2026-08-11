#!/usr/bin/env bash
# Setup and run the beat-synced slideshow generator in a virtual environment.
#
# First-time setup (creates venv, installs deps):
#   ./setup.sh
#
# Then run the tool, e.g.:
#   ./setup.sh --photos ./photos --audio track.mp3 --output slideshow.mp4 --beat-division 2
#
# Any arguments you pass to this script are forwarded straight to
# beat_sync_slideshow.py, so all its --flags work here too.

set -e

VENV_DIR="venv"
SCRIPT="app.py"

# Create the virtual environment if it doesn't already exist.
# Uses "python" (not "python3"/"pip3") so it respects your shell alias --
# on this machine that resolves to 3.14, avoiding the stray 3.13 install.
if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment in ./$VENV_DIR ..."
    python -m venv "$VENV_DIR"
fi

# Activate it
source "$VENV_DIR/bin/activate"

# Some systems have PIP_USER=1 or a pip.conf forcing --user installs, which
# breaks inside a venv ("Can not perform a '--user' install"). Force it off
# for this script regardless of what's set globally.
unset PIP_USER
export PIP_NO_INPUT=1

# Always invoke pip via "python -m pip" rather than a bare pip/pip3 command.
# On systems with multiple Python installs, a standalone "pip"/"pip3" on PATH
# can silently point at a DIFFERENT Python than the one running this venv,
# which causes confusing mismatches. "python -m pip" guarantees we're using
# the pip that belongs to this venv's own interpreter.
echo "Installing dependencies..."
python -m pip install --upgrade pip --quiet
python -m pip install -r requirements.txt --quiet

# If ffmpeg isn't available, moviepy will fail at render time -- warn early
if ! command -v ffmpeg &> /dev/null; then
    echo "WARNING: ffmpeg not found on PATH. moviepy needs it to write video files."
    echo "  macOS:  brew install ffmpeg"
    echo "  Ubuntu: sudo apt install ffmpeg"
fi

# If arguments were passed, run the slideshow generator with them.
# Otherwise, just leave the environment set up and ready.
if [ "$#" -gt 0 ]; then
    python "$SCRIPT" "$@"
else
    echo ""
    echo "Environment ready. Activate it in future shells with:"
    echo "  source $VENV_DIR/bin/activate.csh"
fi
