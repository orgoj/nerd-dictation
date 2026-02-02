#!/bin/bash
WHISPER_DIR="/home/michael/work/src/nerd-dictation/whisper-dictation"
# Spustíme Python a předáme mu všechny argumenty ($@)
exec "$WHISPER_DIR/venv/bin/python" "$WHISPER_DIR/whisper_dictation.py" "$@"
