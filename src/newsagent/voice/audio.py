"""Terminal voice I/O: record from the mic, transcribe (STT), speak (TTS).

Providers (set in .env):
  NEWSAGENT_STT = openai | faster_whisper     (default: openai if OPENAI_API_KEY is set, else faster_whisper)
  NEWSAGENT_TTS = openai | pyttsx3 | none      (default: same rule)
Install extras first:  pip install -e ".[voice]"
"""
from __future__ import annotations

import io
import threading
import wave

from ..config import env

SAMPLE_RATE = 16_000


def _default(kind: str) -> str:
    chosen = env(f"NEWSAGENT_{kind}")
    if chosen:
        return chosen
    return "openai" if env("OPENAI_API_KEY") else ("faster_whisper" if kind == "STT" else "pyttsx3")


def record_until_enter() -> bytes:
    """Record mono 16 kHz audio until the user presses Enter. Returns WAV bytes."""
    import numpy as np
    import sounddevice as sd

    frames: list = []
    stop = threading.Event()

    def callback(indata, _frames, _time, _status):
        frames.append(indata.copy())

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16", callback=callback):
        threading.Thread(target=lambda: (input(), stop.set()), daemon=True).start()
        stop.wait()
    audio = np.concatenate(frames) if frames else np.zeros((0, 1), dtype="int16")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(audio.tobytes())
    return buf.getvalue()


_whisper_model = None


def transcribe(wav_bytes: bytes) -> str:
    provider = _default("STT")
    if provider == "openai":
        from openai import OpenAI
        result = OpenAI().audio.transcriptions.create(
            model=env("NEWSAGENT_STT_MODEL", "gpt-4o-mini-transcribe"),
            file=("speech.wav", wav_bytes, "audio/wav"),
        )
        return result.text.strip()

    global _whisper_model
    from faster_whisper import WhisperModel
    if _whisper_model is None:
        _whisper_model = WhisperModel(env("NEWSAGENT_WHISPER_SIZE", "base.en"), compute_type="int8")
    segments, _ = _whisper_model.transcribe(io.BytesIO(wav_bytes), vad_filter=True)
    return " ".join(s.text.strip() for s in segments).strip()


def speak(text: str) -> None:
    provider = _default("TTS")
    if not text or provider == "none":
        return
    if provider == "openai":
        import numpy as np
        import sounddevice as sd
        from openai import OpenAI
        audio = OpenAI().audio.speech.create(
            model=env("NEWSAGENT_TTS_MODEL", "gpt-4o-mini-tts"),
            voice=env("NEWSAGENT_TTS_VOICE", "alloy"),
            input=text,
            response_format="pcm",   # raw 24 kHz 16-bit mono
        )
        pcm = np.frombuffer(audio.read(), dtype="int16")
        sd.play(pcm, samplerate=24_000)
        sd.wait()
        return

    import pyttsx3
    engine = pyttsx3.init()
    engine.setProperty("rate", 185)
    engine.say(text)
    engine.runAndWait()
