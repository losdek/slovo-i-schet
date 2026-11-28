"""Pre-record every phrase the site speaks, on the local GPU.

Russian: Silero TTS (v5_ru, falls back to v4_ru).  Kyrgyz: Meta MMS-TTS with OpenVoice V2 tone conversion.
Output: audio/<sprite>.mp3 + audio/manifest.js  (window.AUDIO = {key: [sprite, start, dur]}).
Run:  tts/.venv/bin/python tts/gen.py   (from the project root)
"""
import json, os, subprocess, sys, wave
from pathlib import Path

import numpy as np
import torch
import torchaudio.functional as AF

from voice_transfer import VoiceTransfer

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(os.environ.get("TTS_OUTPUT_DIR", ROOT / "audio")).resolve()
SR = 24000
GAP = 0.25  # seconds of silence between clips in a sprite
DEV = "cuda" if torch.cuda.is_available() else "cpu"
RU_SPEAKER = os.environ.get("RU_SPEAKER", "aidar")
VOICE_ASSETS = Path(os.environ.get("TTS_VOICE_ASSETS", Path.home() / ".local/share/spelling-bee-voices"))

data = json.loads((ROOT / "data.js").read_text().split("=", 1)[1].strip().rstrip(";"))

# ---------- Russian numbers 0..99 in words ----------
ONES = "ноль один два три четыре пять шесть семь восемь девять".split()
TEENS = "десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать".split()
TENS = ["", "", "двадцать", "тридцать", "сорок", "пятьдесят", "шестьдесят", "семьдесят", "восемьдесят", "девяносто"]
def ru_num(n):
    if n < 10: return ONES[n]
    if n < 20: return TEENS[n - 10]
    t, o = divmod(n, 10)
    return TENS[t] + ("" if o == 0 else " " + ONES[o])

# ---------- what to say: (sprite, key, lang, text) ----------
items = []
P = data["phrases"]
for r in data["bee"]["rounds"]:
    for w, pos, origin, d, s in r["words"]:
        items += [("ru_bee", f"bee:w:{w}", "ru", w + "."),
                  ("ru_bee", f"bee:d:{w}", "ru", d),
                  ("ru_bee", f"bee:s:{w}", "ru", s),
                  ("ru_bee", f"bee:p:{w}", "ru", data["pos"][pos]),
                  ("ru_bee", f"bee:o:{w}", "ru", origin)]
for k, t in P["ru"].items():
    items.append(("ru_bee", f"ru:p:{k}", "ru", t))
for ch, name in data["ruLetters"].items():
    items.append(("ru_abc", f"ru:l:{ch}", "ru", name + "."))
for n in range(0, 100):
    items.append(("ru_abc", f"ru:n:{n}", "ru", ru_num(n) + "."))
for r in data["tabysh"]["rounds"]:
    for w, tr, s in r["words"]:
        items += [("ky_main", f"tab:w:{w}", "ky", w),
                  ("ky_main", f"tab:s:{w}", "ky", s),
                  ("ru_tr", f"tab:t:{w}", "ru", tr + ".")]
for k, t in P["ky"].items():
    items.append(("ky_main", f"ky:p:{k}", "ky", t))
for ch, name in data["kyLetters"].items():
    items.append(("ky_main", f"ky:l:{ch}", "ky", name))

# ---------- engines ----------
def load_silero():
    for sp in ("v5_ru", "v4_ru"):
        try:
            m, _ = torch.hub.load("snakers4/silero-models", "silero_tts", language="ru", speaker=sp, trust_repo=True)
            m.to(torch.device(DEV))
            print("Silero model:", sp, "on", DEV, "speakers:", getattr(m, "speakers", "?"))
            return m
        except Exception as e:
            print("Silero", sp, "failed:", e)
    sys.exit("No Silero model could be loaded")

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

silero = load_silero()
mms_tok, mms = load_mms()

def say_ru(text):
    a = silero.apply_tts(text=text, speaker=RU_SPEAKER, sample_rate=48000, put_accent=True, put_yo=True)
    return AF.resample(a.detach().float().cpu(), 48000, SR).numpy()

def say_ky_base(text):
    torch.manual_seed(7)
    inp = mms_tok(text, return_tensors="pt").to(DEV)
    if inp["input_ids"].shape[-1] == 0:
        raise ValueError("empty after tokenizing")
    with torch.no_grad():
        w = mms(**inp).waveform[0].float().cpu()
    return AF.resample(w, mms.config.sampling_rate, SR).numpy()

voice = VoiceTransfer(VOICE_ASSETS, DEV)
kyrgyz_reference = "Кыргыз тилиндеги сөздү кунт коюп уккула. Кааласаңар, аны кайталап айтып берем."
russian_reference = "Следующее слово — достопримечательность. Вы можете попросить повторить слово."
source_voice = voice.embedding(say_ky_base(kyrgyz_reference), SR)
target_voice = voice.embedding(say_ru(russian_reference), SR)

def say_ky(text):
    return voice.convert(say_ky_base(text), SR, source_voice, target_voice)

# ---------- synthesize + pack sprites ----------
OUT.mkdir(exist_ok=True)
sprites, manifest, failed = {}, {}, []
for sprite, key, lang, text in items:
    try:
        x = norm(trim(say_ru(text) if lang == "ru" else say_ky(text)))
    except Exception as e:
        failed.append((key, text, str(e))); continue
    buf = sprites.setdefault(sprite, [])
    start = sum(len(c) for c in buf) / SR
    manifest[key] = [sprite, round(start, 3), round(len(x) / SR, 3)]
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
                    "-c:a", "libmp3lame", "-b:a", "48k", str(OUT / f"{name}.mp3")], check=True)
    wav.unlink()
    print(f"{name}.mp3  {len(pcm)/SR:.0f} s")

(OUT / "manifest.js").write_text("window.AUDIO = " + json.dumps(manifest, ensure_ascii=False) + ";\n")
print(f"{len(manifest)} clips, {len(failed)} failed")

# wrap sprites as <script>-loadable files for the page
subprocess.run([sys.executable, str(Path(__file__).with_name("pack.py")), str(OUT)], check=True)
