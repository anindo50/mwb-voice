"""Expressive voice cloning with Chatterbox, which has an emotion ("exaggeration") control.

English uses Resemble's base model; Bangla is the same model with the BanglaBox LoRA merged in.
"""
import re

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

# MIT licensed. Revisions are pinned: upstream changes cannot alter what gets loaded, and
# downloaded files are used without asking the network.
REPO = "EMTIAZZ/banglabox-bangladeshi-bangla-tts"
REVISION = "b3766b4afae25fed3f6a23d81899d8f5ab3c3da3"
BASE_REPO = "ResembleAI/chatterbox"
BASE_REVISION = "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18"
TURBO_REPO = "ResembleAI/chatterbox-turbo"
TURBO_REVISION = "749d1c1a46eb10492095d68fbcf55691ccf137cd"
LORA_SCALE = 192 / 96  # lora_alpha / r from the adapter's config
PREFIX = "base_model.model."

BENGALI = re.compile(r"[\u0980-\u09FF]")
TO_BENGALI_DIGITS = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")
ABBREVIATIONS = {
    "ড.": "ডক্টর", "ডা.": "ডাক্তার", "মো.": "মোহাম্মদ", "মোঃ": "মোহাম্মদ",
    "১ম": "প্রথম", "২য়": "দ্বিতীয়", "৩য়": "তৃতীয়", "৪র্থ": "চতুর্থ", "৫ম": "পঞ্চম",
}
_normalizer = None


def is_bangla(text):
    return bool(BENGALI.search(text))


def strip_tags(text):
    """Reaction tags such as [laugh] work only in the natural English model."""
    return " ".join(re.sub(r"\[[A-Za-z ]+\]", " ", text).split())


def clean(text):
    """Prepare text the way the model was trained: numbers as words, normalized letters."""
    global _normalizer
    from bnnumerizer import numerize
    from bnunicodenormalizer import Normalizer

    _normalizer = _normalizer or Normalizer()

    def fix_word(match):
        word = match.group(0)
        return _normalizer(word)["normalized"] or word

    text = strip_tags(text)
    text = text.translate(TO_BENGALI_DIGITS)
    for short, full in ABBREVIATIONS.items():
        text = re.sub(rf"(?<![\u0980-\u09FF]){re.escape(short)}", full, text)
    text = re.sub(r"(?<=[০-৯]),(?=[০-৯])", "", text)
    text = re.sub(r"([০-৯]+):([০-৯]+)", r"\1 এর \2", text)
    text = re.sub(r"[০-৯]+(?:\.[০-৯]+)?", lambda m: f"{numerize(m.group(0))} ", text)
    text = re.sub(r"[\u0980-\u09FF\u200c\u200d]+", fix_word, text)
    text = re.sub(r"\s+([,.!?;\u0964])", r"\1", text)
    return " ".join(text.split())


def _base_weights(device):
    return load_file(hf_hub_download(REPO, "pretrained_models/t3_cfg.safetensors", revision=REVISION), device=device)


def _merged_weights(device):
    """Base T3 weights with the LoRA folded in, so no extra library is needed at run time."""
    state = _base_weights(device)
    adapter = load_file(hf_hub_download(REPO, "checkpoint/adapter/adapter_model.safetensors", revision=REVISION), device=device)
    used = set()
    for key in adapter:
        name = key.removeprefix(PREFIX)
        if name.endswith(".lora_A.weight"):
            other = key.replace(".lora_A.", ".lora_B.")
            target = name.replace(".lora_A.weight", ".weight")
            delta = adapter[other].float() @ adapter[key].float()
            state[target] = state[target] + LORA_SCALE * delta.to(state[target].dtype)
            used |= {key, other}
        elif ".lora_" not in name:  # fully retrained text layers
            state[name.replace(".modules_to_save", "").replace(".default", "")] = adapter[key]
            used.add(key)
    if used != set(adapter):
        raise RuntimeError(f"Unexpected adapter contents: {sorted(set(adapter) - used)[:5]}")
    return state


def load(device, english=False):
    from chatterbox.models.s3gen import S3Gen
    from chatterbox.models.t3 import T3
    from chatterbox.models.t3.modules.t3_config import T3Config
    from chatterbox.models.tokenizers import EnTokenizer
    from chatterbox.models.voice_encoder import VoiceEncoder
    from chatterbox.tts import ChatterboxTTS

    if english:
        tokenizer = EnTokenizer(hf_hub_download(BASE_REPO, "tokenizer.json", revision=BASE_REVISION))
        state = _base_weights(device)
    else:
        tokenizer = EnTokenizer(hf_hub_download(REPO, "pretrained_models/tokenizer.json", revision=REVISION))
        state = _merged_weights(device)
    with torch.device(device):  # building in main memory is very slow on a PC that is short of it
        t3 = T3(T3Config(text_tokens_dict_size=state["text_emb.weight"].shape[0]))
    t3.load_state_dict(state, strict=True)
    del state
    t3.to(device).eval()

    ve = VoiceEncoder()
    ve.load_state_dict(load_file(hf_hub_download(BASE_REPO, "ve.safetensors", revision=BASE_REVISION)))
    # Turbo's audio stage needs 2 steps instead of 10: several times faster on a processor, and the
    # voice measured about as close.
    s3gen = S3Gen(meanflow=True)
    s3gen.load_state_dict(load_file(hf_hub_download(TURBO_REPO, "s3gen_meanflow.safetensors", revision=TURBO_REVISION)), strict=True)
    for part in (ve, s3gen):
        part.to(device).eval()
    return ChatterboxTTS(t3, s3gen, ve, tokenizer, device)


def generate(tts, text, exaggeration, cfg_weight, temperature):
    options = {"exaggeration": exaggeration, "cfg_weight": cfg_weight, "temperature": temperature}
    if is_bangla(text):
        # "[bn]" marks the language; the model was trained with it on every sentence.
        return tts.generate("[bn]" + text, repetition_penalty=1.5, **options)
    return tts.generate(text, **options)


def trim(wav, sr):
    """Cut the silence or faint noise the model can leave around a sentence."""
    frame = sr // 100
    samples = wav.squeeze(0)
    count = samples.numel() // frame
    if not count:
        return wav
    level = samples[: count * frame].reshape(count, frame).pow(2).mean(1).sqrt()
    loud = torch.nonzero(level > 0.01).flatten()
    if not len(loud):
        return wav
    start = max(0, int(loud[0]) - 5) * frame
    end = min(count, int(loud[-1]) + 12) * frame
    return samples[start:end].unsqueeze(0)
