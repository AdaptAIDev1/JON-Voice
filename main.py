#!/usr/bin/env python3
"""
Real-time STT -> LLM -> TTS loop for Jetson/Linux

Design:
- Whisper runs on the GPU (CUDA) using a small model to avoid OOM.
- Ollama runs on CPU (num_gpu=0) so it won't fight Whisper for VRAM.
- Mic captured at native rate; resampled to 16 kHz for Whisper.
- TTS via pico2wave + aplay (SVOX Pico TTS), no pyttsx3 dependency.

Prereqs:
  sudo apt install -y libttspico-utils alsa-utils
"""

import os
import sys
import json
import requests
import numpy as np
import tempfile
import subprocess
import shlex
import re

import speech_recognition as sr
import whisper
import pyaudio
import torch


# =========================
# Config
# =========================

# --- Whisper (GPU) ---
# Start with tiny.en on CUDA; move up cautiously to base.en only if stable.
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "tiny.en")
WHISPER_DEVICE = "cuda"  # GPU

# Optional CUDA perf knobs (safe on Jetson)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.benchmark = True

# --- Ollama (CPU to preserve GPU VRAM for Whisper) ---
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODELS = [
    "llama3.2:1b",   # tiny
    "gemma:2b",
    # "gemma:7b",    # only after proving stability (likely OOM on Jetson)
]
OLLAMA_OPTIONS = {
    "num_ctx": 256,
    "num_predict": 128,
    "num_gpu": 0,     # keep LLM off the GPU so Whisper has the VRAM it needs
    # "num_thread": 4,
}

# Mic / recognition behavior
LISTEN_TIMEOUT = 5
PHRASE_TIME_LIMIT = 15
AMBIENT_CALIBRATION_SEC = 1

# Preferred mic detection
# Will try to find a device whose name contains this substring (case-insensitive),
# e.g. "hyperx" for a HyperX mic. You can override via env var MIC_NAME_SUBSTR.
MIC_PREFERRED_NAME_SUBSTR = os.environ.get("MIC_NAME_SUBSTR", "hyperx").lower()

# --- Pico TTS ---
PICO_LANG = os.environ.get("PICO_LANG", "en-US")  # en-US, en-GB, es-ES, fr-FR, etc.
PICO_MAX_CHARS = 3500  # pico2wave can choke on very long strings
PICO_PLAYER = os.environ.get("PICO_PLAYER", "aplay")  # set to 'paplay' if using PulseAudio


# =========================
# Helper: Clean LLM output for TTS
# =========================

def clean_llm_output(text: str) -> str:
    """
    Remove markdown/formatting so TTS doesn't read out asterisks, backticks, etc.
    """
    if not text:
        return text

    # Remove bold/italic markdown markers
    text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)  # **bold**
    text = re.sub(r'\*(.*?)\*', r'\1', text)      # *italics*

    # Remove headings (leading #, ##, ###)
    text = re.sub(r'^\s*#+\s*', '', text, flags=re.MULTILINE)

    # Remove inline code `like this`
    text = re.sub(r'`([^`]*)`', r'\1', text)

    # Remove fenced code blocks ```...```
    text = re.sub(r'```[\s\S]*?```', '', text)

    # Remove stray asterisks that might be left
    text = text.replace('*', '')

    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text


# =========================
# TTS (pico2wave + aplay)
# =========================

def _pico_say(text: str) -> None:
    if not text:
        return

    # chunk long text for safety
    chunks = [text[i:i + PICO_MAX_CHARS] for i in range(0, len(text), PICO_MAX_CHARS)]

    for chunk in chunks:
        # synthesize to a temp wav
        with tempfile.NamedTemporaryFile(prefix="pico_", suffix=".wav", delete=False) as tf:
            wav_path = tf.name

        try:
            cmd_say = (
                f'pico2wave -l {shlex.quote(PICO_LANG)} '
                f'-w {shlex.quote(wav_path)} {shlex.quote(chunk)}'
            )
            subprocess.run(cmd_say, shell=True, check=True)

            # play it
            subprocess.run([PICO_PLAYER, wav_path], check=True)
        finally:
            try:
                os.remove(wav_path)
            except FileNotFoundError:
                pass


def speak(text: str) -> None:
    try:
        _pico_say(text)
    except subprocess.CalledProcessError as e:
        print(f"[WARN] pico2wave/{PICO_PLAYER} failed: {e}")
    except Exception as e:
        print(f"[WARN] TTS failed: {e}")


# =========================
# Ollama helpers
# =========================

def _ollama_post(payload):
    try:
        r = requests.post(OLLAMA_URL, json=payload, timeout=90)
        if r.ok:
            return True, r.text, r.status_code
        else:
            print(f"[OLLAMA] HTTP {r.status_code}. Body:\n{r.text}\n")
            return False, r.text, r.status_code
    except Exception as e:
        return False, f"(Ollama exception: {e})", -1


def query_ollama(prompt: str) -> str:
    base = {"prompt": prompt, "stream": False, "options": OLLAMA_OPTIONS}
    last_err = None

    for model in OLLAMA_MODELS:
        payload = dict(base)
        payload["model"] = model
        print(f"[OLLAMA] Trying model: {model} ...")
        ok, body, status = _ollama_post(payload)
        if ok:
            try:
                j = json.loads(body)
                print(f"[OLLAMA] Using model: {model}")
                return j.get("response", "(no reply)")
            except Exception as e:
                return f"(Ollama decode error for {model}: {e})"
        else:
            last_err = f"(HTTP {status}) {body[:500]}".strip()
            if status in (500, 404):
                print(f"[OLLAMA] {model} failed (status {status}). Trying next...")
                continue
            break

    return f"(Ollama error) {last_err or 'No models succeeded.'}"


# =========================
# Audio helpers
# =========================

def list_pyaudio_input_devices():
    p = pyaudio.PyAudio()
    devices = []
    try:
        for i in range(p.get_device_count()):
            info = p.get_device_info_by_index(i)
            if info.get('maxInputChannels', 0) > 0:
                devices.append((i, info.get('name', f"Device {i}")))
    finally:
        p.terminate()
    return devices


def get_device_default_rate(device_index: int):
    p = pyaudio.PyAudio()
    try:
        info = p.get_device_info_by_index(device_index)
        rate = int(info.get("defaultSampleRate", 16000))
        name = info.get("name", f"Device {device_index}")
        return rate, name
    finally:
        p.terminate()


def resample_to_16k(audio_np: np.ndarray, src_rate: int) -> np.ndarray:
    """
    Linear interpolation to 16 kHz (dependency-free).
    Expects mono float32 in [-1,1].
    """
    if src_rate == 16000 or len(audio_np) == 0:
        return audio_np

    duration_sec = len(audio_np) / float(src_rate)
    new_len = int(duration_sec * 16000)
    if new_len <= 0:
        return np.zeros(0, dtype=np.float32)

    x_old = np.linspace(0.0, duration_sec, num=len(audio_np), endpoint=False, dtype=np.float32)
    x_new = np.linspace(0.0, duration_sec, num=new_len, endpoint=False, dtype=np.float32)
    return np.interp(x_new, x_old, audio_np).astype(np.float32)


def transcribe_audio(model, audio_bytes: bytes, src_rate: int, use_fp16: bool) -> str:
    """
    Raw PCM16 -> float32 mono -> resample to 16k -> Whisper.
    """
    audio_np = np.frombuffer(audio_bytes, np.int16).astype(np.float32) / 32768.0
    audio_16k = resample_to_16k(audio_np, src_rate)
    result = model.transcribe(audio_16k, fp16=use_fp16)
    return (result.get('text') or "").strip()


# =========================
# Whisper loader (GPU)
# =========================

def load_whisper_model():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available but GPU was requested. Check drivers / JetPack.")

    try:
        print(f"[WHISPER] Loading '{WHISPER_MODEL}' on CUDA (fp16)...")
        model = whisper.load_model(WHISPER_MODEL, device=WHISPER_DEVICE)
        torch.cuda.empty_cache()
        return model
    except Exception as e:
        raise RuntimeError(f"Failed to load Whisper on CUDA: {e}")


# =========================
# Main
# =========================

def main():
    print("Loading Whisper model...")
    model = load_whisper_model()
    recognizer = sr.Recognizer()

    devices = list_pyaudio_input_devices()
    if not devices:
        print("[ERROR] No input devices found by PyAudio.")
        sys.exit(1)

    print("Detected PyAudio input devices:")
    for idx, name in devices:
        print(f"  {idx}: {name}")

    # Try to find preferred device by name substring (e.g. "hyperx")
    selected_idx = None
    selected_name = None

    if MIC_PREFERRED_NAME_SUBSTR:
        for idx, name in devices:
            if MIC_PREFERRED_NAME_SUBSTR in name.lower():
                selected_idx = idx
                selected_name = name
                print(f"[INFO] Found preferred mic by name match: device {idx} ('{name}')")
                break

    # If no name match, fall back to device 0 if it exists
    if selected_idx is None:
        valid_indices = {d[0] for d in devices}
        if 0 in valid_indices:
            selected_idx = 0
            selected_name = next(name for idx, name in devices if idx == 0)
            print(f"[INFO] Preferred mic name not found. Defaulting to device 0 ('{selected_name}').")
        else:
            # As a last resort, use the first available input device
            selected_idx, selected_name = devices[0]
            print(f"[WARN] Device 0 not available. Using first input device {selected_idx}: '{selected_name}'.")

    device_idx = selected_idx
    device_rate, device_name = get_device_default_rate(device_idx)
    mic = sr.Microphone(device_index=device_idx, sample_rate=device_rate)

    print(f"\n[INFO] Using device '{device_name}' (id {device_idx}) @ {device_rate} Hz")
    print("[INFO] Calibrating for ambient noise...")

    try:
        with mic as source:
            recognizer.adjust_for_ambient_noise(source, duration=AMBIENT_CALIBRATION_SEC)
            print("[INFO] Ready. Speak when you see 'Listening...'\n")

            while True:
                try:
                    print("Listening...")
                    audio = recognizer.listen(
                        source,
                        timeout=LISTEN_TIMEOUT,
                        phrase_time_limit=PHRASE_TIME_LIMIT
                    )
                except sr.WaitTimeoutError:
                    print("[INFO] No speech detected (timeout).")
                    continue

                print("Transcribing...")
                try:
                    # Use fp16 since we're on CUDA
                    text = transcribe_audio(model, audio.get_raw_data(), device_rate, use_fp16=True)
                except Exception as e:
                    print(f"[ERROR] Transcription failed: {e}")
                    torch.cuda.empty_cache()  # free any cached blocks
                    continue

                if text:
                    print(f"You said: {text}")
                    print("Querying Ollama (CPU)...")
                    reply = query_ollama(text)

                    # Clean LLM output before speaking so it doesn't say asterisks, backticks, etc.
                    cleaned_reply = clean_llm_output(reply)

                    print(f"Ollama replied (cleaned): {cleaned_reply}")
                    speak(cleaned_reply)
                else:
                    print("[INFO] Empty transcription. Try again.")

    except KeyboardInterrupt:
        print("\nExiting on user interrupt.")
    except Exception as ex:
        print(f"[FATAL] Unexpected error: {ex}")


if __name__ == "__main__":
    main()
