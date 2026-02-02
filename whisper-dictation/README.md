# Whisper Dictation (ndw)

High-accuracy Czech dictation using OpenAI Whisper `large-v3` model accelerated by NVIDIA GPU (GTX 1070).

## Usage
- `ndw`: Start dictation in foreground.
- `ndw-pause`: Toggle pause/resume via global hotkey (sends `SIGUSR1`).

## Status Sounds
- **High pitch (0.1s)**: Resume / Start (Ready to speak)
- **Low pitch (0.4s)**: Pause (Recording stopped)

## Known Issues / TODO
- **Internal Terminal Pause**: Handling `Ctrl+C` for pause inside the terminal is unreliable in Python and often causes the process to exit entirely. 
- **Recommendation**: Always use the `ndw-pause` command for reliable pausing.
- **Incremental rewrite**: Current phrase-based approach is stable but has higher latency than word-by-word.
