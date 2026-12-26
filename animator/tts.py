"""
Offline voiceover with Kokoro-82M (ONNX build, CPU, no torch): one clip per beat, then the beat timings
the renderer uses, so the picture always waits for the voice.

Voices: Kokoro's Indian voices (hf_alpha, hf_beta female; hm_omega, hm_psi male) reading English with
English phonemes gives Indian-accented English. Any other Kokoro voice works too (bf_emma, am_michael ...).

Model files (~350 MB) download once from the kokoro-onnx GitHub release into ANIMATOR_TTS_DIR
(default ~/.cache/jeeqgen-animator).
"""
import os
import re
import urllib.request
import wave
from typing import List, Optional, Tuple

RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
FILES = ("kokoro-v1.0.onnx", "voices-v1.0.bin")
DEFAULT_VOICE = os.getenv("ANIMATOR_VOICE", "hf_alpha")
GAP = 0.35                                   # silence between beats
TAIL = 0.6


def model_dir() -> str:
    d = os.getenv("ANIMATOR_TTS_DIR") or os.path.join(os.path.expanduser("~"), ".cache", "jeeqgen-animator")
    os.makedirs(d, exist_ok=True)
    return d


def ensure_models() -> Tuple[str, str]:
    d = model_dir()
    paths = []
    for f in FILES:
        p = os.path.join(d, f)
        if not os.path.exists(p) or os.path.getsize(p) < 1_000_000:
            print(f"[tts] downloading {f} (one time)...", flush=True)
            tmp = p + ".part"
            urllib.request.urlretrieve(RELEASE + f, tmp)
            os.replace(tmp, p)
        paths.append(p)
    return paths[0], paths[1]


_kokoro = None


def engine():
    global _kokoro
    if _kokoro is None:
        from kokoro_onnx import Kokoro
        onnx, voices = ensure_models()
        _kokoro = Kokoro(onnx, voices)
    return _kokoro


# Say symbols the way a teacher would
_SPOKEN = [
    (r"ε₀|ε0|\bepsilon[_ ]?0\b|\beps0\b", "epsilon naught"), (r"μ₀|\bmu[_ ]?0\b", "mu naught"),
    (r"θ", "theta"), (r"ω", "omega"), (r"α", "alpha"), (r"β", "beta"), (r"λ", "lambda"), (r"μ", "mu"),
    (r"ρ", "rho"), (r"σ", "sigma"), (r"τ", "tau"), (r"φ", "phi"), (r"Δ", "delta"), (r"π", "pi"),
    (r"(\d)\s?m/s²", r"\1 metres per second squared"), (r"(\d)\s?m/s\b", r"\1 metres per second"),
    (r"(\d)\s?kg\b", r"\1 kilograms"), (r"(\d)\s?cm\b", r"\1 centimetres"), (r"(\d)\s?mm\b", r"\1 millimetres"),
    (r"(\d)\s?km\b", r"\1 kilometres"), (r"(\d)\s?m\b", r"\1 metres"), (r"(\d)\s?N\b", r"\1 newtons"),
    (r"(\d)\s?J\b", r"\1 joules"), (r"(\d)\s?W\b", r"\1 watts"), (r"(\d)\s?V\b", r"\1 volts"),
    (r"(\d)\s?A\b", r"\1 amperes"), (r"(\d)\s?Ω", r"\1 ohms"), (r"(\d)\s?μF\b", r"\1 microfarads"),
    (r"(\d)\s?Hz\b", r"\1 hertz"), (r"(\d)\s?K\b", r"\1 kelvin"), (r"(\d)\s?°C", r"\1 degrees Celsius"),
    (r"(\d)\s?°", r"\1 degrees"), (r"(\d)\s?mol\b", r"\1 moles"), (r"(\d)\s?s\b", r"\1 seconds"),
    (r"\^2\b|²", " squared"), (r"\^3\b|³", " cubed"), (r"√", "root "), (r"≈", " about "), (r"→", " to "),
]


def speakable(text: str) -> str:
    t = str(text)
    for pat, rep in _SPOKEN:
        t = re.sub(pat, rep, t)
    return re.sub(r"\s+", " ", t).strip()


def synth(text: str, voice: str = DEFAULT_VOICE, speed: float = 1.05):
    k = engine()
    samples, sr = k.create(speakable(text), voice=voice, speed=speed, lang="en-gb" if voice.startswith("b") else "en-us")
    return samples, sr


def voiceover(says: List[str], out_wav: str, voice: Optional[str] = None, speed: float = 1.05,
              min_total: float = 15.0, max_total: float = 20.0) -> List[List[float]]:
    """Synthesize every beat, fit the total into [min_total, max_total] and write one WAV.
    Returns [[start, end], ...] in seconds, one per beat."""
    import numpy as np
    voice = voice or DEFAULT_VOICE
    for attempt in range(3):
        clips = [synth(s, voice, speed) for s in says]
        sr = clips[0][1]
        total = sum(len(c) / sr for c, _ in clips) + GAP * (len(clips) - 1)
        if total <= max_total or speed >= 1.24:
            break
        speed = min(1.25, speed * total / max_total + 0.02)       # talk a little faster rather than cut words
    gap = GAP
    if total < min_total:                                           # breathe more between beats, up to 1.2 s
        gap = min(1.2, GAP + (min_total - total) / max(1, len(clips) - 1))
    timings, parts, t = [], [], 0.0
    lead = 0.4                                                      # let the first shot settle
    parts.append(np.zeros(int(lead * sr), dtype=np.float32))
    t = lead
    for i, (c, _) in enumerate(clips):
        d = len(c) / sr
        timings.append([round(t, 3), round(t + d, 3)])
        parts.append(c.astype(np.float32))
        t += d
        if i < len(clips) - 1:
            parts.append(np.zeros(int(gap * sr), dtype=np.float32))
            t += gap
    parts.append(np.zeros(int(TAIL * sr), dtype=np.float32))
    audio = np.concatenate(parts)
    peak = float(np.max(np.abs(audio))) or 1.0
    pcm = (audio / peak * 0.89 * 32767).astype("<i2")
    with wave.open(out_wav, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    # a beat stays on screen until the next one starts
    for i in range(len(timings) - 1):
        timings[i][1] = timings[i + 1][0] - 0.02
    return timings


def estimate_timings(says: List[str], wps: float = 2.7) -> List[List[float]]:
    """Timings without audio (dry runs, dataset checks)."""
    from animator.spec import words
    t, out = 0.4, []
    for s in says:
        d = words(s) / wps + 0.2
        out.append([round(t, 3), round(t + d, 3)])
        t += d + GAP
    for i in range(len(out) - 1):
        out[i][1] = out[i + 1][0] - 0.02
    return out
