#!/usr/bin/env python3
import os
import sys
import subprocess
import time
import argparse
import numpy as np
from faster_whisper import WhisperModel
import select
import signal
import threading

# FILTERED PHRASES - text in this list will not be typed
FILTERED_PHRASES = [
    "Titulky vytvořil JohnyX.",
    "www.hradeckralove.org",
]

# 1. PÍPNUTÍ
def play_pip(action):
    try:
        freq = 800 if action == "resume" else 400
        duration = 0.1 if action == "resume" else 0.4
        os.system(f'play -q -n synth {duration} sine {freq} > /dev/null 2>&1 &')
    except:
        pass

class AudioReader(threading.Thread):
    """Continuously reads audio from pipe so no data is lost during transcription."""

    def __init__(self, proc_stdout, sample_rate, chunk_duration=0.1):
        super().__init__(daemon=True)
        self.proc_stdout = proc_stdout
        self.chunk_bytes = int(sample_rate * chunk_duration * 2)  # 16-bit = 2 bytes/sample
        self._lock = threading.Lock()
        self._chunks = []
        self._last_rms = 0.0
        self._running = True
        self._eof = False

    def run(self):
        while self._running:
            try:
                raw = self.proc_stdout.read(self.chunk_bytes)
            except ValueError:
                break
            if not raw:
                self._eof = True
                break
            chunk = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            rms = float(np.sqrt(np.mean(chunk**2))) if len(chunk) > 0 else 0.0
            with self._lock:
                self._chunks.append(chunk)
                self._last_rms = rms

    def take_audio(self):
        """Return all accumulated audio and clear internal buffer."""
        with self._lock:
            if not self._chunks:
                return np.array([], dtype=np.float32)
            result = np.concatenate(self._chunks)
            self._chunks.clear()
            return result

    @property
    def last_rms(self):
        with self._lock:
            return self._last_rms

    @property
    def eof(self):
        return self._eof

    def stop(self):
        self._running = False


def type_text(text, args):
    if not text: return
    stripped_text = text.strip()
    if stripped_text in FILTERED_PHRASES:
        sys.stderr.write(f" [FILTERED EXACT PHRASE: {stripped_text}]\n")
        return
    sys.stderr.write(f" [TYPE] {text}\n")
    subprocess.run(["xdotool", "type", "--clearmodifiers", "--delay", "0", "--", text], check=False)

def run_dictation(args):
    # State management using local variables
    class State:
        paused = False
        exit_requested = False

    state = State()

    def update_status_file():
        status = "PAUSED" if state.paused else "LIVE"
        try:
            with open("/tmp/ndw.status", "w") as f:
                f.write(status)
            # Ensure the file is readable by everyone to avoid permission issues
            os.chmod("/tmp/ndw.status", 0o666)
        except Exception as e:
            sys.stderr.write(f"Error updating status file: {e}\n")

    def toggle_pause(signum=None, frame=None):
        state.paused = not state.paused
        status = "PAUSED" if state.paused else "RESUMED"
        timestamp = time.strftime('%H:%M:%S')
        sys.stderr.write(f"\n--- {status} {timestamp} ---\n")
        play_pip("pause" if state.paused else "resume")
        update_status_file()

    def handle_sigint(signum, frame):
        sys.stderr.write("\n--- EXITING... ---\n")
        state.exit_requested = True

    # SIGINT (Ctrl+C) is critical.
    # Python's default behavior is to raise KeyboardInterrupt.
    # By setting a handler, we override this, but we MUST make sure
    # the main loop doesn't collapse.
    signal.signal(signal.SIGINT, handle_sigint)
    signal.signal(signal.SIGUSR1, toggle_pause)

    sys.stderr.write("--- ACTIVATING AUDIO ---\n")
    play_pip("resume")
    update_status_file()
    cmd = ["pw-cat", "--record", "--format=s16", "--rate", str(args.sample_rate), "--channels=1", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=sys.stderr)

    sys.stderr.write(f"--- LOADING MODEL ({args.model.upper()}) ---\n")
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"

    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type, local_files_only=args.offline)
    sys.stderr.write("--- SYSTEM READY (ndw-pause to toggle) ---\n")
    sys.stderr.write("--- Controls: Ctrl+C = EXIT | 'p' ENTER = RESUME (if paused via ndw-pause) ---\n")

    # Audio reader thread - reads from pipe continuously, even during transcription
    reader = AudioReader(proc.stdout, args.sample_rate)
    reader.start()

    audio_buffer = np.array([], dtype=np.float32)
    last_process_time = time.time()

    # THE MAIN LOOP must be extremely resilient
    while not state.exit_requested:
        try:
            if reader.eof:
                break

            # select ONLY on stdin for keyboard commands, 0.1s timeout
            r, _, _ = select.select([sys.stdin], [], [], 0.1)

            if sys.stdin in r:
                line = sys.stdin.readline().lower()
                if 'p' in line and state.paused:
                    state.paused = False
                    sys.stderr.write("\n--- RESUMED ---\n")
                    play_pip("resume")
                    update_status_file()
                elif 'q' in line:
                    state.exit_requested = True

            now = time.time()

            if state.paused:
                reader.take_audio()  # discard audio during pause
                audio_buffer = np.array([], dtype=np.float32)
                last_process_time = now
                continue

            # Grab ALL audio accumulated since last check (including during transcription)
            new_audio = reader.take_audio()
            if len(new_audio) > 0:
                audio_buffer = np.append(audio_buffer, new_audio)

            rms = reader.last_rms

            if rms >= args.vad_threshold:
                last_process_time = now

            if (rms < args.vad_threshold and (now - last_process_time > args.silence_limit)) or len(audio_buffer) > args.sample_rate * args.buffer_limit:
                if len(audio_buffer) > args.sample_rate * 0.5:
                    segments, _ = model.transcribe(audio_buffer, language=args.lang, beam_size=args.beam_size, vad_filter=True, initial_prompt=args.prompt)
                    phrase = " ".join([s.text for s in segments if s.no_speech_prob < 0.4]).strip()
                    if phrase: type_text(phrase + " ", args)
                audio_buffer = np.array([], dtype=np.float32)
                last_process_time = time.time()

            if args.debug or (int(now * 5) % 5 == 0):
                sys.stderr.write(f"\r[LIVE] Vol: {rms:.4f} | Buf: {len(audio_buffer)/args.sample_rate:.1f}s ")
                sys.stderr.flush()

        except (KeyboardInterrupt, InterruptedError):
            # The signal handler has already run and updated state.
            # We just need to keep the loop going.
            continue
        except Exception as e:
            if not state.exit_requested:
                sys.stderr.write(f"\nCRITICAL ERROR: {e}\n")
                break

    reader.stop()
    proc.terminate()
    try:
        if os.path.exists("/tmp/ndw.status"):
            os.remove("/tmp/ndw.status")
    except:
        pass
    sys.stderr.write("\n--- DISCONNECTED ---\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Whisper Dictation CLI")
    parser.add_argument("--model", default="large-v3", help="Whisper model size")
    parser.add_argument("--beam-size", type=int, default=5, help="Beam size for transcription")
    parser.add_argument("--device", default="cuda", help="cuda or cpu")
    parser.add_argument("--compute-type", default="int8", help="int8, float16, etc.")
    parser.add_argument("--lang", default="cs", help="Language code")
    parser.add_argument("--sample-rate", type=int, default=16000, help="Audio sample rate")
    parser.add_argument("--vad-threshold", type=float, default=0.01, help="RMS threshold for silence")
    parser.add_argument("--silence-limit", type=float, default=0.8, help="Seconds of silence to trigger transcription")
    parser.add_argument("--buffer-limit", type=float, default=7.0, help="Max seconds of audio before forced transcription")
    parser.add_argument("--offline", type=bool, default=True, help="Force offline mode")
    parser.add_argument("--prompt", default="Diktování v češtině.", help="Initial prompt for Whisper")
    parser.add_argument("--debug", action="store_true", help="Zobrazit podrobné ladicí informace")
    args = parser.parse_args()
    run_dictation(args)
