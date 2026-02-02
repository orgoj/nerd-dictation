#!/usr/bin/env python3
import os
import sys
import subprocess
import time
import numpy as np

# Okamžitě hlásíme start
sys.stderr.write("--- [1/5] STARTING SCRIPT ---\n")

# 1. Start audio capture (PW-CAT)
SAMPLE_RATE = 44100
sys.stderr.write("--- [2/5] ACTIVATING AUDIO (pw-cat) ---\n")
try:
    cmd = ["pw-cat", "--record", "--format=s16", "--rate", str(SAMPLE_RATE), "--channels=1", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=sys.stderr)
    sys.stderr.write(">>> Audio stream opened. Headset should have beeped.\n")
except Exception as e:
    sys.stderr.write(f"!!! FAILED TO START AUDIO: {e}\n")
    sys.exit(1)

# 2. Imports (can be slow)
sys.stderr.write("--- [3/5] IMPORTING LIBRARIES (Whisper/NumPy) ---\n")
from faster_whisper import WhisperModel
sys.stderr.write(">>> Libraries loaded.\n")

# 3. Model Loading
sys.stderr.write("--- [4/5] LOADING MODEL INTO GPU (LARGE-V3) ---\n")
os.environ["HF_HUB_OFFLINE"] = "1" # Force offline
try:
    # Explicitly set compute_type to int8 for GTX 1070 stability
    model = WhisperModel("large-v3", device="cuda", compute_type="int8", local_files_only=True)
    sys.stderr.write(">>> GPU Model loaded successfully.\n")
except Exception as e:
    sys.stderr.write(f"!!! GPU Load failed: {e}. Retrying online...\n")
    os.environ["HF_HUB_OFFLINE"] = "0"
    model = WhisperModel("large-v3", device="cuda", compute_type="int8")

sys.stderr.write("--- [5/5] SYSTEM READY! STARTING STREAM ---\n")

def type_text(text):
    if not text: return
    sys.stderr.write(f"\n[TYPING] {text}\n")
    subprocess.run(["xdotool", "type", "--clearmodifiers", "--delay", "0", "--", text], check=False)

def run_dictation():
    audio_buffer = np.array([], dtype=np.float32)
    last_processed_pos = 0
    last_heartbeat = time.time()
    last_transcribe = time.time()
    
    try:
        while True:
            # Read chunk (0.1s)
            raw_data = proc.stdout.read(8820)
            if not raw_data:
                sys.stderr.write("\n!!! LOST AUDIO STREAM !!!\n")
                break
            
            chunk = np.frombuffer(raw_data, dtype=np.int16).astype(np.float32) / 32768.0
            audio_buffer = np.append(audio_buffer, chunk)
            
            now = time.time()
            
            # Heartbeat every 1 second
            if now - last_heartbeat > 1.0:
                rms = np.sqrt(np.mean(chunk**2)) if len(chunk) > 0 else 0
                sys.stderr.write(f"\r[HEARTBEAT] {time.strftime('%H:%M:%S')} | Audio Vol: {rms:.4f} | Buf: {len(audio_buffer)/SAMPLE_RATE:.1f}s ")
                sys.stderr.flush()
                last_heartbeat = now

            # Transcribe logic
            if now - last_transcribe > 1.5 and len(audio_buffer) > last_processed_pos + (SAMPLE_RATE * 0.5):
                new_audio = audio_buffer[last_processed_pos:]
                
                # Resample to 16kHz
                audio_16k = np.interp(
                    np.linspace(0, len(new_audio), int(len(new_audio) * 16000 / SAMPLE_RATE)),
                    np.arange(len(new_audio)),
                    new_audio
                ).astype(np.float32)

                segments, _ = model.transcribe(
                    audio_16k, 
                    language="cs", 
                    beam_size=5,
                    vad_filter=True,
                    vad_parameters=dict(min_silence_duration_ms=700),
                    no_speech_threshold=0.6
                )
                
                current_text = ""
                for s in segments:
                    if s.no_speech_prob < 0.6:
                        current_text += s.text
                current_text = current_text.strip()
                if current_text:
                    sys.stderr.write(f"\n[RECOGNIZED] '{current_text}'")
                    type_text(current_text + " ")
                
                last_processed_pos = len(audio_buffer)
                last_transcribe = now

            # Buffer cleanup
            if len(audio_buffer) > SAMPLE_RATE * 30:
                audio_buffer = audio_buffer[last_processed_pos:]
                last_processed_pos = 0

    except KeyboardInterrupt:
        sys.stderr.write("\n--- USER STOPPED (Ctrl+C) ---\n")
    finally:
        proc.terminate()

if __name__ == "__main__":
    run_dictation()
