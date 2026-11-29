"""Generate clear English (Silero v3_en) and Kyrgyz (Meta MMS) word recordings for the spelling games."""
import json, os, subprocess, sys, wave
from pathlib import Path

import numpy as np
import torch
import torchaudio.functional as AF


ROOT = Path(__file__).resolve().parent.parent
OUT = Path(os.environ.get("TTS_OUTPUT_DIR", ROOT / "audio")).resolve()
SR = 24000
GAP = 0.4   # seconds of silence between clips in a sprite
PAD = 0.12  # each clip window starts/ends this much inside the silence, so MP3 decoder delay never clips a word
DEV = "cuda" if torch.cuda.is_available() else "cpu"
VOICE_ASSETS = Path(os.environ.get("TTS_VOICE_ASSETS", Path.home() / ".local/share/spelling-bee-voices"))

data = json.loads((ROOT / "data.js").read_text().split("=", 1)[1].strip().rstrip(";"))

def local_model(filename):
    path = VOICE_ASSETS / filename
    model = torch.package.PackageImporter(str(path)).load_pickle("tts_models", "model")
    model.to(torch.device(DEV))
    return model

def load_mms():
    from transformers import VitsModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("facebook/mms-tts-kir")
    m = VitsModel.from_pretrained("facebook/mms-tts-kir").to(DEV).eval()
    print("MMS kir on", DEV)
    return tok, m

def trim(x, thr=0.01):
    idx = np.where(np.abs(x) > thr)[0]
    if len(idx) == 0: return x
    a = max(idx[0] - int(0.03 * SR), 0); b = min(idx[-1] + int(0.08 * SR), len(x))
    return x[a:b]

def norm(x):
    p = np.max(np.abs(x)) or 1.0
    return (x / p * 0.89).astype(np.float32)

en = local_model("v3_en.pt")
mms_tok, mms = load_mms()
# Clarity first: each language keeps its own native voice (no voice conversion, which smeared the sounds),
# words are spoken a little slower, Kyrgyz with less sampling noise so every letter is articulated.
EN_SPEAKER = os.environ.get("EN_SPEAKER", "en_0")
mms.speaking_rate = mms.config.speaking_rate = float(os.environ.get("KY_RATE", "0.85"))   # < 1 is slower; model default noise

def say_en(word):
    ssml = f'<speak><prosody rate="slow">{word}.</prosody></speak>'
    audio = en.apply_tts(ssml_text=ssml, speaker=EN_SPEAKER, sample_rate=48000)
    return AF.resample(audio.detach().float().cpu(), 48000, SR).numpy()

def say_ky(text):
    torch.manual_seed(7)
    inp = mms_tok(text, return_tensors="pt").to(DEV)
    if inp["input_ids"].shape[-1] == 0:
        raise ValueError("empty after tokenizing")
    with torch.no_grad():
        w = mms(**inp).waveform[0].float().cpu()
    return AF.resample(w, mms.config.sampling_rate, SR).numpy()

def say_word(word, lang):
    return say_en(word) if lang == "bee" else say_ky(word)

items = [(sprite, f"{lang}:w:{word}", lang, word)
         for lang, sprite in (("bee", "en_bee"), ("tab", "ky_main"))
         for level in data["bee" if lang == "bee" else "tabysh"]["rounds"]
         for word in level["words"]]

# ---------- synthesize + pack sprites ----------
OUT.mkdir(exist_ok=True)
sprites, manifest, failed = {}, {}, []
for sprite, key, lang, text in items:
    try:
        x = norm(trim(say_word(text, lang)))
    except Exception as e:
        failed.append((key, text, str(e))); continue
    buf = sprites.setdefault(sprite, [])
    if not buf: buf.append(np.zeros(int(GAP * SR), np.float32))   # lead-in silence before the first clip too
    start = sum(len(c) for c in buf) / SR
    manifest[key] = [sprite, round(start - PAD, 3), round(len(x) / SR + 2 * PAD, 3)]
    buf += [x, np.zeros(int(GAP * SR), np.float32)]

if failed:
    for key, text, error in failed:
        print(f"  FAILED {key} {text!r}: {error}", file=sys.stderr)
    sys.exit(f"{len(failed)} clips failed. Existing audio files were kept.")

for name, chunks in sprites.items():
    pcm = (np.clip(np.concatenate(chunks), -1, 1) * 32767).astype("<i2")
    wav = OUT / f"{name}.wav"
    with wave.open(str(wav), "wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(SR); f.writeframes(pcm.tobytes())
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-ac", "1", "-ar", str(SR),
                    "-c:a", "libmp3lame", "-b:a", "80k", str(OUT / f"{name}.mp3")], check=True)
    wav.unlink()
    print(f"{name}.mp3  {len(pcm)/SR:.0f} s")

import hashlib
ver = hashlib.sha1(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:10]
(OUT / "manifest.js").write_text(f'window.AUDIO_VER = "{ver}";\nwindow.AUDIO = ' + json.dumps(manifest, ensure_ascii=False) + ";\n")
print(f"{len(manifest)} clips, {len(failed)} failed")

# wrap sprites as <script>-loadable files for the page
subprocess.run([sys.executable, str(Path(__file__).with_name("pack.py")), str(OUT)], check=True)
