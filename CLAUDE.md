# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**nerd-dictation** is an offline speech-to-text utility for Linux using the VOSK-API. It's a single-file Python script (~2000 lines) with manual activation via begin/end commands, designed to be simple, hackable, and have zero overhead.

## Architecture

### Single-File Design

The entire application is in the `nerd-dictation` executable Python script. Key architectural sections:

1. **General Utilities** (lines ~47-136): File operations, non-blocking I/O, command execution
2. **Input Simulation Backends** (lines ~139-299): XDOTOOL, YDOTOOL, DOTOOL, WTYPE, STDOUT
3. **Custom Configuration** (lines ~302+): User config loading from `~/.config/nerd-dictation/nerd-dictation.py`
4. **Number Parsing** (class `from_words_to_digits`): Converts words to digits ("three hundred" → "300")
5. **Text Processing Pipeline**: Handles VOSK output, applies user transforms, simulates typing
6. **Main Entry Points**: `main_begin()`, `main_end()`, `main_cancel()`, `main_suspend()`

### Cookie-Based IPC

Commands communicate via a temporary cookie file (default: `/tmp/nerd-dictation.cookie`):
- `begin` creates the file and monitors its mtime for changes
- `end`/`cancel`/`suspend`/`resume` touch the file to signal the process
- This allows keyboard shortcuts to control dictation without process management

### Audio Input Backends

Supports three recording methods (selected via `--input`):
- **PAREC** (default): PulseAudio recording via `parec` command
- **SOX**: Alternative using `sox` command (see `readme-sox.rst`)
- **PW-CAT**: PipeWire recording via `pw-cat` command

### Input Simulation Backends

Supports six keystroke simulation methods (selected via `--simulate-input-tool`):
- **XDOTOOL** (default): X11 only, uses `xdotool type` command
- **YDOTOOL**: X11/Wayland/TTY, requires setup (see `readme-ydotool.rst`)
- **DOTOOL/DOTOOLC**: X11/Wayland/TTY, maintains persistent process for DOTOOL
- **WTYPE**: Wayland only
- **STDOUT**: Prints text with Ctrl-H for backspaces (debugging)

### User Configuration

Users can define `~/.config/nerd-dictation/nerd-dictation.py` with a `nerd_dictation_process(text)` function to:
- Replace words/phrases (e.g., "i" → "I", "data type" → "data-type")
- Add punctuation (e.g., "period" → ".")
- Implement custom actions via keywords
- Return empty string to suppress output

See `examples/default/nerd-dictation.py` for reference implementation.

## Development Commands

### Environment Setup

```bash
# Install dependencies (uses mise and uv)
mise install
mise run install

# Or manually
python3 -m venv .venv
source .venv/bin/activate
pip install vosk
```

### Code Quality

```bash
# Format code (line length: 119)
black nerd-dictation

# Type checking (strict mode)
mypy --strict nerd-dictation

# Linting
pylint nerd-dictation --disable=C0103,C0111,C0301,C0302,C0415,E0401,E0611,I1101,R0801,R0902,R0903,R0912,R0913,R0914,R0915,R1705,W0212,W0703
```

### Testing

```bash
# Run number conversion tests
./tests/from_words_to_digits.py

# Watch mode for tests (requires inotifywait)
bash -c 'while true; do inotifywait -e close_write nerd-dictation tests/from_words_to_digits.py ; tests/from_words_to_digits.py ; done'
```

### Manual Testing

```bash
# Download a language model first
mkdir -p ~/.config/nerd-dictation
cd ~/.config/nerd-dictation
wget https://alphacephei.com/kaldi/models/vosk-model-small-en-us-0.15.zip
unzip vosk-model-small-en-us-0.15.zip
mv vosk-model-small-en-us-0.15 model

# Test dictation
./nerd-dictation begin &
# Speak now...
./nerd-dictation end
```

## Key Implementation Details

### Message Output Convention

- **ALL user-facing messages go to `sys.stderr`** (not stdout)
- This allows `--output=STDOUT` to emit clean text without mixing in status messages
- Only the transcribed text itself should appear on stdout

### Recording Startup Optimization

Recording starts IMMEDIATELY before importing VOSK to avoid missing initial speech. Heavy imports (like `vosk`) are deferred until after recording begins.

### Continuous vs Deferred Mode

- **Deferred** (`--defer-output`): Accumulates text, outputs on exit. No typing during speech.
- **Continuous** (default): Types text as recognized. Use `--continuous` flag for long sessions to avoid reprocessing entire session on each update.

### Number Processing

The `from_words_to_digits` class converts spoken numbers to digits:
- Handles ordinals: "first" → "1st", "twenty third" → "23rd"
- Handles sequences: "two four six eight" → "2,468"
- Configurable via `--numbers-as-digits`, `--numbers-use-separator`, `--numbers-min-value`

### Suspend/Resume

Allows keeping VOSK loaded in memory while stopping recording and pausing the process. Useful for slow systems or large language models. Use `--suspend-on-start` to begin suspended.

## File Paths

- User config: `~/.config/nerd-dictation/nerd-dictation.py`
- Language model: `~/.config/nerd-dictation/model` (override with `--vosk-model-dir`)
- Cookie file: `/tmp/nerd-dictation.cookie` (override with `--cookie`)

## Important Constraints

- Python 3.6+ required (uses type hints, but 3.6-compatible syntax like `Optional["Type"]` strings)
- Single-file codebase - only built-in modules except `vosk`
- No background processes - manual activation only
- VOSK outputs lowercase text - capitalization must be handled in user config

## User Communication & Instruction Following

- **STRICT ADHERENCE**: When the user provides a specific instruction or exact string (e.g., for filtering), follow it LITERALLY without any variations, "smart" adjustments, or additional cases.
- **COMMIT POLICY**: "Commit" ALWAYS means performing a physical `git commit` with clear messages. Never use it as a synonym for "done".
- **WHISPER DICTATION (ndw)**: The user uses a custom Whisper-based setup (`ndw`) on a GTX 1070. High accuracy and immediate hardware activation (beeping) are priorities.
- **DEBUGGING**: Always provide clear, real-time heartbeat and status logs (stderr) when developing real-time tools.
- **KNOWN ISSUES**: In `ndw`, terminal-based pause via `Ctrl+C` is unreliable and may exit the process. Use the external `ndw-pause` command (SIGUSR1) for consistent behavior.
