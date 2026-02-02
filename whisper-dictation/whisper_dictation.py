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

def play_beep():
    try:
        subprocess.run(["pw-play", "/usr/share/sounds/freedesktop/stereo/message-new-instant.oga"], check=False)
    except:
        pass

def type_text(text, args):
    if not text: return
    if text.strip() == "Titulky vytvořil JohnyX.":
        sys.stderr.write(f" [FILTERED EXACT PHRASE: {text.strip()}]\n")
        return
    sys.stderr.write(f" [TYPE] {text}\n")
    subprocess.run(["xdotool", "type", "--clearmodifiers", "--delay", "0", "--", text], check=False)

def run_dictation(args):
    paused = False
    exit_requested = False

    def toggle_pause(signum=None, frame=None):
        nonlocal paused
        paused = not paused
        status = "PAUSED" if paused else "RESUMED"
        sys.stderr.write(f"\n--- {status} ---\n")

    def handle_sigint(signum, frame):
        nonlocal paused, exit_requested
        if paused:
            sys.stderr.write("\n--- EXITING... ---\n")
            exit_requested = True
        else:
            sys.stderr.write("\n--- PAUSED (Press Ctrl+C again to EXIT or 'p' ENTER to RESUME) ---\n")
            paused = True

    # Register signals
    signal.signal(signal.SIGUSR1, toggle_pause)
    signal.signal(signal.SIGINT, handle_sigint)

    sys.stderr.write("--- ACTIVATING AUDIO ---\n")
    play_beep()
    cmd = ["pw-cat", "--record", "--format=s16", "--rate", str(args.sample_rate), "--channels=1", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=sys.stderr)

    sys.stderr.write(f"--- LOADING MODEL ({args.model.upper()}) ---\n")
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type, local_files_only=args.offline)
    sys.stderr.write("--- SYSTEM READY ---\n")
    sys.stderr.write("--- Controls: Ctrl+C = PAUSE | 'p' ENTER = RESUME | Ctrl+C (while paused) = EXIT ---\n")

    audio_buffer = np.array([], dtype=np.float32)
    last_process_time = time.time()
    
    try:
        while not exit_requested:
            # Multi-input monitoring
            r, _, _ = select.select([sys.stdin, proc.stdout], [], [], 0.05)
            
            if sys.stdin in r:
                line = sys.stdin.readline().lower()
                if 'p' in line:
                    if paused: toggle_pause()
                elif 'q' in line:
                    exit_requested = True

            if proc.stdout in r:
                raw_data = proc.stdout.read(int(args.sample_rate * 0.1 * 2))
                if not raw_data: break
                
                now = time.time()
                if paused:
                    audio_buffer = np.array([], dtype=np.float32)
                    last_process_time = now
                    if int(now * 2) % 2 == 0:
                        sys.stderr.write(f"\r[PAUSED] {time.strftime('%H:%M:%S')} ")
                        sys.stderr.flush()
                    continue

                chunk = np.frombuffer(raw_data, dtype=np.int16).astype(np.float32) / 32768.0
                audio_buffer = np.append(audio_buffer, chunk)
                rms = np.sqrt(np.mean(chunk**2)) if len(chunk) > 0 else 0
                
                silence_timeout = rms < args.vad_threshold and (now - last_process_time > args.silence_limit)
                buffer_full = len(audio_buffer) > args.sample_rate * args.buffer_limit
                
                if (silence_timeout or buffer_full) and len(audio_buffer) > args.sample_rate * 0.5:
                    segments, _ = model.transcribe(audio_buffer, language=args.lang, beam_size=args.beam_size, vad_filter=True, initial_prompt=args.prompt)
                    phrase = " ".join([s.text for s in segments if s.no_speech_prob < 0.4]).strip()
                    if phrase: type_text(phrase + " ", args)
                    audio_buffer = np.array([], dtype=np.float32)
                    last_process_time = now
                
                if rms >= args.vad_threshold: last_process_time = now
                if args.debug or (int(now * 5) % 5 == 0):
                    sys.stderr.write(f"\r[LIVE] Vol: {rms:.4f} | Buf: {len(audio_buffer)/args.sample_rate:.1f}s ")
                    sys.stderr.flush()

    finally:
        proc.terminate()
        sys.stderr.write("--- DISCONNECTED ---\n")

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
