"""Generate English (Eugene) and Kyrgyz (Aidar) word recordings for the spelling games."""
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

ru = local_model("v5_6_ru.pt")
en = local_model("v3_en.pt")
mms_tok, mms = load_mms()

def say_en_base(text):
    audio = en.apply_tts(text=text, speaker="en_0", sample_rate=SR)
    return audio.detach().float().cpu().numpy()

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
def speaker_embedding(speaker):
    audio = ru.apply_tts(text=russian_reference, speaker=speaker, sample_rate=48000)
    return voice.embedding(audio.detach(), 48000)

en_source = voice.embedding(say_en_base("Listen to the word, then write it down."), SR)
en_target = speaker_embedding("eugene")
ky_target = speaker_embedding(RU_SPEAKER)

def say_word(word, lang):
    if lang == "bee":
        return voice.convert(say_en_base(word + "."), SR, en_source, en_target)
    return voice.convert(say_ky_base(word), SR, source_voice, ky_target)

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
