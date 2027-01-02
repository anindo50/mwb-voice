"""Binary Voice Studio: local neural voice cloning server (Chatterbox-Turbo)."""
import gc
import io
import json
import os
import random
import re
import threading
import wave
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(__file__).resolve().parent
VOICES = ROOT / "voices"
# Keep the model download inside the project instead of the user profile.
os.environ.setdefault("HF_HOME", str(ROOT / "models"))

import librosa
import numpy as np
import torch

import bangla
import sample

PORT = 18765
MAX_UPLOAD = 20 * 1024 * 1024
MAX_TEXT = 5000
CLOSE_MATCH = 0.87  # likeness (see below) at which another take is not worth the wait
STATIC = {"/", "/index.html", "/classic.html", "/studio.js", "/dictionary.js"}
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _-]{0,39}")
RESERVED = re.compile(r"(?i)(con|prn|aux|nul|com\d|lpt\d)")

# mood: (exaggeration, cfg_weight, temperature, pause length). Higher exaggeration gives more
# pitch movement and energy; lower cfg_weight gives a looser, less rushed delivery.
MOODS = {
    "natural": (0.6, 0.4, 0.55, 1.0),
    "calm": (0.25, 0.5, 0.4, 1.4),
    "sad": (0.35, 0.3, 0.5, 1.7),
    "happy": (0.9, 0.3, 0.6, 0.9),
    "excited": (1.25, 0.3, 0.7, 0.7),
    "angry": (1.1, 0.45, 0.65, 0.8),
}
MOOD_TAG = re.compile(r"\[(" + "|".join(MOODS) + r")\]", re.I)

lock = threading.Lock()  # one GPU job at a time
model = None
language = None  # which model is loaded; only one fits comfortably in 6 GB
conditionals = {}  # (sample file, mtime) -> prepared voice
advice_cache = {}  # (sample file, mtime) -> tips for a better recording


def get_model(wanted):
    global model, language
    if language != wanted:
        model = language = None
        conditionals.clear()
        gc.collect()
        torch.cuda.empty_cache()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading {wanted} voice model on {device} (first run downloads it)...", flush=True)
        if wanted != "English":
            model = bangla.load(device, english=wanted == "Expressive English")
        else:
            model = load_turbo(device)
        language = wanted
        print("Model ready.", flush=True)
    return model


def load_turbo(device):
    from chatterbox.tts_turbo import REPO_ID, ChatterboxTurboTTS
    from huggingface_hub import snapshot_download

    # Use finished files without asking the network, so a dropped connection cannot stop the app
    # and nothing is downloaded twice.
    needed = ("t3_turbo_v1.safetensors", "s3gen_meanflow.safetensors", "ve.safetensors", "vocab.json",
              "merges.txt", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "conds.pt")
    try:
        folder = Path(snapshot_download(REPO_ID, local_files_only=True))
        if all((folder / name).is_file() for name in needed):
            return ChatterboxTurboTTS.from_local(folder, device)
    except FileNotFoundError:
        pass
    return ChatterboxTurboTTS.from_local(snapshot_download(REPO_ID, allow_patterns=list(needed)), device)


def voice_path(name, mood="natural"):
    if mood not in MOODS:
        raise ValueError("Unknown mood.")
    if not NAME.fullmatch(name) or name != name.strip() or RESERVED.fullmatch(name):
        raise ValueError("Voice name: 1-40 letters, numbers, spaces, - or _.")
    return VOICES / (f"{name}.wav" if mood == "natural" else f"{name}.{mood}.wav")


def split_text(text, limit=280):
    """Break long text at sentence ends, then commas/spaces, into model-sized chunks."""
    chunks, current = [], ""
    for sentence in re.split(r"(?<=[.!?;\u0964])\s+|\n+", text.strip()):
        while len(sentence) > limit:
            cut = sentence.rfind(", ", 0, limit)
            if cut < limit // 3:
                cut = sentence.rfind(" ", 0, limit)
            if cut <= 0:
                cut = limit - 1
            if current:
                chunks.append(current)
                current = ""
            chunks.append(sentence[: cut + 1].strip())
            sentence = sentence[cut + 1 :].strip()
        if not sentence:
            continue
        if current and len(current) + len(sentence) + 1 > limit:
            chunks.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks


def split_moods(text, mood):
    """"Hi. [sad] Bye." -> [(mood, "Hi."), ("sad", "Bye.")]"""
    pieces = MOOD_TAG.split(text)
    moods = [mood] + [m.lower() for m in pieces[1::2]]
    return [(m, t.strip()) for m, t in zip(moods, pieces[::2]) if t.strip()]


def pause_after(chunk, scale):
    """People do not pause for the same time after every sentence."""
    base = {",": 0.12, "!": 0.24, "?": 0.34, "\u2026": 0.5}.get(chunk[-1], 0.3)
    if chunk.endswith("..."):
        base = 0.5
    return base * scale * random.uniform(0.85, 1.2)


def likeness(tts, samples):
    """How close generated speech is to the cloned voice, from -1 to 1."""
    wav = librosa.resample(samples, orig_sr=tts.sr, target_sr=16000)
    made = tts.ve.embeds_from_wavs([wav], sample_rate=16000).mean(axis=0)
    real = tts.conds.t3.speaker_emb.detach().cpu().numpy().reshape(-1)
    return float(made @ real / (np.linalg.norm(made) * np.linalg.norm(real) + 1e-9))


def complete_take(tts, make, letters):
    """Make one take; try again if its length shows that words were skipped or repeated."""
    best = None
    for _ in range(3):
        try:
            samples = bangla.trim(make(), tts.sr).squeeze(0).numpy()
        except RuntimeError as error:
            if "Kernel size" not in str(error):
                raise
            continue  # the model stopped before saying anything
        pace = len(samples) / tts.sr / letters
        if letters < 20 or 0.035 <= pace <= 0.13:  # very short texts vary too much to judge
            return samples
        off = abs(np.log(pace / 0.07))
        if best is None or off < best[0]:
            best = (off, samples)
    if best is None:
        raise ValueError("The model could not say that text. Try again or change the wording.")
    return best[1]


def best_take(tts, make, takes, letters):
    """Every take comes out a little different: keep the one that sounds most like the voice."""
    options = []
    for _ in range(takes):
        samples = complete_take(tts, make, letters)
        if takes == 1:
            return samples
        score = likeness(tts, samples)
        options.append((score, samples))
        if score >= CLOSE_MATCH:
            return samples
    # A take far shorter or longer than the others has skipped or repeated words.
    middle = float(np.median([len(o) for _, o in options]))
    usable = [o for o in options if 0.7 * middle <= len(o[1]) <= 1.4 * middle] or options
    return max(usable, key=lambda o: o[0])[1]


def speak(name, text, mood="natural", strength=1.0, takes=1):
    if not voice_path(name, mood).is_file() and not voice_path(name).is_file():
        raise ValueError("That voice no longer exists.")
    segments = split_moods(text, mood)
    if bangla.is_bangla(text):
        wanted, limit = "Bangla", 150
    elif all(m == "natural" for m, _ in segments):
        wanted, limit = "English", 280  # the only model that can laugh, sigh and so on
    else:
        wanted, limit = "Expressive English", 200
    if wanted != "English":
        clean = bangla.clean if wanted == "Bangla" else bangla.strip_tags
        segments = [(m, clean(t)) for m, t in segments]
    jobs = [(m, chunk) for m, t in segments for chunk in split_text(t, limit) if re.search(r"\w", chunk)]
    if not jobs:
        raise ValueError("There are no words to speak.")
    parts = []
    with lock:
        tts = get_model(wanted)
        for index, (m, chunk) in enumerate(jobs):
            exaggeration, cfg_weight, temperature, pause = MOODS[m]
            use_sample(tts, name, m, wanted)
            if wanted == "English":
                make = partial(tts.generate, chunk, temperature=0.8)
            else:
                if m != "natural":
                    exaggeration = mood_level(exaggeration, strength, wanted)
                make = partial(bangla.generate, tts, chunk, exaggeration, cfg_weight, temperature)
            parts.append(sample.level(best_take(tts, make, takes, len(chunk)), tts.sr, -19))
            if index < len(jobs) - 1:
                parts.append(np.zeros(int(tts.sr * pause_after(chunk, pause)), dtype=np.float32))
        sr = tts.sr
    return to_wav(np.concatenate(parts), sr)


def mood_level(exaggeration, strength, engine):
    change = (exaggeration - 0.5) * strength
    if engine == "Bangla" and change > 0:
        change *= 1.4  # the Bangla model was trained at one fixed level and reacts less
    return min(1.8, max(0.1, 0.5 + change))


def use_sample(tts, name, mood, engine):
    """Clone from the recording made in this mood if there is one, else the normal recording."""
    path = voice_path(name, mood)
    if not path.is_file():
        path = voice_path(name)
    key = (path.name, path.stat().st_mtime_ns)
    if key not in conditionals:
        if engine == "English":
            tts.prepare_conditionals(sample.prepare(path), norm_loudness=False)
        else:
            tts.prepare_conditionals(sample.prepare(path))
        conditionals[key] = tts.conds
    tts.conds = conditionals[key]


def voice_advice(path):
    key = (path.name, path.stat().st_mtime_ns)
    if key not in advice_cache:
        try:
            advice_cache[key] = sample.advice(path)
        except Exception as error:  # advice must never stop the voice list from loading
            print(f"Could not check {path.name}: {error}", flush=True)
            advice_cache[key] = []
    return advice_cache[key]


def list_voices():
    names = sorted(p.stem for p in VOICES.glob("*.wav") if "." not in p.stem)
    return [
        {"name": n, "moods": [m for m in MOODS if voice_path(n, m).is_file()], "advice": voice_advice(voice_path(n))}
        for n in names if NAME.fullmatch(n)
    ]


def to_wav(samples, sr):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(sr)
        out.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    return buffer.getvalue()


def save_voice(name, data, mood="natural"):
    path = voice_path(name, mood)
    if mood != "natural" and not voice_path(name).is_file():
        raise ValueError(f"Save a natural recording of this voice first, then add the {mood} one.")
    with wave.open(io.BytesIO(data), "rb") as audio:
        seconds = audio.getnframes() / audio.getframerate()
    if seconds <= 5.5:
        raise ValueError(f"Sample is {seconds:.1f}s. Use at least 6 seconds (10-20 is best).")
    VOICES.mkdir(exist_ok=True)
    path.write_bytes(data)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def reply(self, status, body, kind="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def allowed(self, write=False):
        # Refuse other websites: DNS rebinding (Host) and cross-site requests (custom header).
        host = self.headers.get("Host", "").split(":")[0]
        if host not in ("127.0.0.1", "localhost") or (write and self.headers.get("X-Studio") != "1"):
            self.reply(403, {"error": "Forbidden"})
            return False
        return True

    def body(self):
        size = int(self.headers.get("Content-Length") or 0)
        if not 0 < size <= MAX_UPLOAD:
            raise ValueError("Upload is empty or too large.")
        return self.rfile.read(size)

    def do_GET(self):
        if not self.allowed():
            return
        path = urlparse(self.path).path
        if path == "/api/voices":
            return self.reply(200, list_voices())
        if path in STATIC:
            return super().do_GET()
        self.reply(404, {"error": "Not found"})

    def do_HEAD(self):
        self.reply(405, {"error": "Not supported"})

    def do_POST(self):
        if not self.allowed(write=True):
            return
        url = urlparse(self.path)
        try:
            if url.path == "/api/voices":
                query = parse_qs(url.query)
                save_voice(query.get("name", [""])[0], self.body(), query.get("mood", ["natural"])[0])
                return self.reply(200, {"ok": True})
            if url.path == "/api/speak":
                job = json.loads(self.body())
                text = str(job.get("text", "")).strip()
                if not text or len(text) > MAX_TEXT:
                    raise ValueError(f"Enter 1-{MAX_TEXT} characters of text.")
                strength = min(1.5, max(0.3, float(job.get("strength", 1))))
                takes = min(3, max(1, int(job.get("takes", 1))))
                audio = speak(str(job.get("voice", "")), text, str(job.get("mood", "natural")), strength, takes)
                return self.reply(200, audio, "audio/wav")
            self.reply(404, {"error": "Not found"})
        except (ValueError, wave.Error, EOFError) as error:
            self.reply(400, {"error": str(error)})
        except Exception as error:
            import traceback

            traceback.print_exc()
            self.reply(500, {"error": f"{type(error).__name__}: {error}"})

    def do_DELETE(self):
        if not self.allowed(write=True):
            return
        path = urlparse(self.path).path
        try:
            if not path.startswith("/api/voices/"):
                return self.reply(404, {"error": "Not found"})
            name = unquote(path[len("/api/voices/") :])
            for mood in MOODS:
                voice_path(name, mood).unlink(missing_ok=True)
            self.reply(200, {"ok": True})
        except ValueError as error:
            self.reply(400, {"error": str(error)})


class Server(ThreadingHTTPServer):
    # On Windows, address reuse would let a second copy share the port with an old one.
    allow_reuse_address = False


def main():
    try:
        server = Server(("127.0.0.1", PORT), Handler)
    except OSError:
        print(f"Port {PORT} is busy: Voice Studio is probably already open in another window.")
        print("Close that window (or press Ctrl+C in it), then run START.bat again.", flush=True)
        return
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"Binary Voice Studio: {url}\nKeep this window open. Press Ctrl+C to stop.", flush=True)
    if not os.environ.get("STUDIO_NO_BROWSER"):
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
