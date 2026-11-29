"""Generate English and Kyrgyz word recordings for the spelling games with OmniVoice, cloned from tts/refs/."""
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

# OmniVoice (k2-fsa): one voice per language, cloned from a short reference recording the user picked,
# so every word sounds like the same person. Short single words are unreliable without a reference.
from omnivoice import OmniVoice
REFS = {
    "bee": (ROOT / "tts/refs/en.wav", "Anchor. Ancient. Anxious.", "en"),
    "tab": (ROOT / "tts/refs/ky.wav", "Мектеп. Үй. Таң. Көпөлөк. Чабалекей. Жөргөмүш.", "ky"),
}
ov = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map=DEV, dtype=torch.float16)
prompts = {k: ov.create_voice_clone_prompt(ref_audio=str(a), ref_text=t) for k, (a, t, _) in REFS.items()}
GEN = dict(num_step=64, guidance_scale=2.0, position_temperature=1.0, speed=0.88, fade_duration=0.02, pad_duration=0.08)

def trim(x, thr=0.01):
    idx = np.where(np.abs(x) > thr)[0]
    if len(idx) == 0: return x
    a = max(idx[0] - int(0.03 * SR), 0); b = min(idx[-1] + int(0.08 * SR), len(x))
    return x[a:b]

def norm(x):
    p = np.max(np.abs(x)) or 1.0
    return (x / p * 0.89).astype(np.float32)

def say_word(word, lang):
    text = word[0].upper() + word[1:] + "."
    last, best = None, None
    for seed in (7, 19, 31, 43, 59, 71):               # retry with another seed if a take comes out empty or odd
        torch.manual_seed(seed)
        try:
            a = ov.generate(text=text, language=REFS[lang][2], voice_clone_prompt=prompts[lang], **GEN)[0]
        except Exception as e:
            last = e; continue
        a = np.asarray(a, dtype=np.float32).reshape(-1)
        a = AF.resample(torch.from_numpy(a), ov.sampling_rate, SR).numpy() if ov.sampling_rate != SR else a
        voiced = (np.abs(a) > 0.02).sum() / SR
        if 0.12 < voiced and len(a) / SR < 0.35 + 0.22 * len(word):
            return a
        if len(a) / SR < 0.35 + 0.3 * len(word) and (best is None or voiced > best[0]): best = (voiced, a)
        last = ValueError(f"odd take: {len(a)/SR:.2f}s, voiced {voiced:.2f}s")
    if best is not None:
        print(f"  kept best take for {word!r} (voiced {best[0]:.2f}s)")
        return best[1]
    raise last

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
