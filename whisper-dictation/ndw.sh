#!/bin/bash
WHISPER_DIR="/home/michael/work/src/nerd-dictation/whisper-dictation"
# Spustíme přímo python skript, který hned zapne nahrávání
exec "$WHISPER_DIR/venv/bin/python" "$WHISPER_DIR/whisper_dictation.py"
