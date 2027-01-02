"""Get a voice recording ready for cloning.

The voice models take the speaking style from only the first 10-15 seconds. So: remove rumble,
shorten pauses, and put the best part first. Noise reduction was tried and left out: it made the
samples measure less like the real voice without making the clones better.
The saved recording itself is never changed.
"""
import io

import librosa
import numpy as np
import pyloudnorm
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

SR = 24000
FRAME = SR // 100  # 10 ms
WINDOW = 15  # seconds of speech the models take the style from
PAUSE = 35  # frames; longer pauses are shortened to this


def _levels(x):
    """Level in dB of every 10 ms, in the range where speech is strongest."""
    band = sosfiltfilt(butter(4, [150, 4000], "bandpass", fs=SR, output="sos"), x)
    count = len(band) // FRAME
    power = (band[: count * FRAME].reshape(count, FRAME) ** 2).mean(1)
    power = np.convolve(power, np.ones(5) / 5, mode="same")
    return 10 * np.log10(power + 1e-10)


def _speech(levels):
    """True for each 10 ms that holds speech, and the distance from speech to noise in dB."""
    noise, loud = np.percentile(levels, 5), np.percentile(levels, 90)
    speech = levels > max(noise + 0.3 * (loud - noise), loud - 35)
    speech = np.convolve(speech, np.ones(17), mode="same") > 0  # keep soft starts and ends of words
    return speech, loud - noise


def _phrases(speech):
    """[(start, end)] in frames, one for each stretch of speech."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], speech.astype(int), [0]))))
    return [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a >= 25]


def _load(path):
    x, _ = librosa.load(path, sr=SR, mono=True)
    # Hum and handling bumps sit below the voice.
    return sosfiltfilt(butter(4, 70, "highpass", fs=SR, output="sos"), x)


def clean(path):
    """The recording as prepared samples at SR."""
    x = _load(path)
    levels = _levels(x)
    speech, _ = _speech(levels)
    phrases = _phrases(speech)
    if not phrases:
        raise ValueError("No speech was found in that recording.")

    # Start at the phrase that gives the strongest, steadiest speech for the next WINDOW seconds.
    def score(first):
        used, values = 0, []
        for a, b in phrases[first:]:
            values.append(levels[a:b])
            used += b - a
            if used >= WINDOW * 100:
                break
        values = np.concatenate(values)
        return values.mean() - 0.5 * values.std() - 20 * max(0, 1 - used / (WINDOW * 100))

    first = max(range(len(phrases)), key=score)
    fade = np.linspace(0, 1, FRAME)
    parts = []
    for i in list(range(first, len(phrases))) + list(range(first)):
        a, b = phrases[i]
        part = x[a * FRAME : b * FRAME].copy()
        part[:FRAME] *= fade
        part[-FRAME:] *= fade[::-1]
        gap = phrases[i + 1][0] - b if i + 1 < len(phrases) else PAUSE
        parts += [part, np.zeros(min(gap, PAUSE) * FRAME)]
    out = np.concatenate(parts)
    if len(out) < 5.2 * SR:  # the models refuse less than 5 seconds
        out = x
    return level(out, SR, -27)  # the loudness Chatterbox-Turbo expects


def level(x, sr, target):
    """Bring speech to an even loudness without clipping."""
    loudness = pyloudnorm.Meter(sr).integrated_loudness(x) if len(x) > 0.5 * sr else -np.inf
    if np.isfinite(loudness):
        x = x * 10 ** ((target - loudness) / 20)
    peak = np.abs(x).max()
    return (x * (0.95 / peak) if peak > 0.95 else x).astype(np.float32)


def prepare(path):
    """The prepared recording as an in-memory WAV file."""
    buffer = io.BytesIO()
    sf.write(buffer, clean(path), SR, format="WAV", subtype="FLOAT")
    buffer.seek(0)
    return buffer


def advice(path):
    """What would make this recording a better one to clone; empty if it is fine."""
    x = _load(path)
    speech, distance = _speech(_levels(x))
    seconds = sum(b - a for a, b in _phrases(speech)) / 100
    tips = []
    if seconds < 10:
        tips.append(f"only {seconds:.0f} s of speech (10-20 s is best)")
    if distance < 30:
        tips.append("background noise is high: use a quieter room and sit closer to the microphone")
    power = np.abs(librosa.stft(x.astype(np.float32), n_fft=1024, hop_length=256)) ** 2
    freq = np.fft.rfftfreq(1024, 1 / SR)
    loud = power[:, power.sum(0) >= np.percentile(power.sum(0), 60)].mean(1)
    high, low = loud[(freq > 2000) & (freq < 8000)].sum(), loud[(freq > 100) & (freq < 1000)].sum()
    if high < low * 10 ** (-25 / 10):
        tips.append("sounds muffled: turn off microphone effects or try another microphone")
    return tips
