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
    "tab": (ROOT / "tts/refs/ky.wav", "Мектеп. Үй. Көпөлөк. Чабалекей. Жөргөмүш.", "ky"),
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

def max_gap(a):
    """Longest silence inside the spoken part — a stutter or a dropout sounds like a lag."""
    env = np.convolve(np.abs(a), np.ones(240) / 240, "same") > 0.015
    idx = np.where(env)[0]
    if len(idx) < 2: return 9.0
    inner = env[idx[0]:idx[-1]]
    gap = run = 0
    for v in inner:
        run = 0 if v else run + 1
        gap = max(gap, run)
    return gap / SR

def take(text, lang, seed):
    torch.manual_seed(seed)
    a = ov.generate(text=text, language=REFS[lang][2], voice_clone_prompt=prompts[lang], **GEN)[0]
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    return AF.resample(torch.from_numpy(a), ov.sampling_rate, SR).numpy() if ov.sampling_rate != SR else a

import hashlib as _h
CACHE = Path(os.environ.get("TTS_CACHE", Path.home() / ".cache/spelling-bee-tts")); CACHE.mkdir(parents=True, exist_ok=True)
_REFSIG = _h.sha1(b"".join(open(r[0], "rb").read() for r in REFS.values()) + repr(GEN).encode()).hexdigest()[:10]

def say_word(word, lang):
    """Cached per word, so an interrupted run continues where it stopped."""
    f = CACHE / f"{_REFSIG}-{lang}-{_h.sha1(word.encode()).hexdigest()[:12]}.npy"
    if f.exists(): return np.load(f)
    a = _say_word(word, lang)
    np.save(f, a)
    return a

def _say_word(word, lang):
    """English: first good take. Kyrgyz: best of three takes (fewest pauses inside the word)."""
    text = word[0].upper() + word[1:] + "."
    letters = len(word.replace(" ", ""))
    good = []
    for seed in (7, 19, 31, 43, 59, 71):
        try:
            a = take(text, lang, seed)
        except Exception:
            continue
        voiced = (np.abs(a) > 0.02).sum() / SR
        dur = len(a) / SR
        if voiced < 0.12 or dur > 0.45 + 0.25 * letters:
            continue
        good.append((max_gap(a), dur, a))
        if lang == "bee" and good[-1][0] < 0.16:
            return a
        if lang == "tab" and len(good) >= 3:
            break
    if not good:
        raise ValueError("no usable take")
    good.sort(key=lambda g: (g[0] > 0.16, g[0], g[1]))
    return good[0][2]

items, seen = [], set()
for lang, base in (("bee", "en_bee"), ("tab", "ky_main")):
    for li, level in enumerate(data["bee" if lang == "bee" else "tabysh"]["rounds"]):
        for word in level["words"]:
            if (lang, word) in seen: continue          # a word repeated in a later level is recorded once
            seen.add((lang, word))
            items.append((f"{base}{li}" if lang == "bee" else base, f"{lang}:w:{word}", lang, word))
ONLY = os.environ.get("ONLY")                            # e.g. ONLY=tab to re-record just one language
if ONLY: items = [it for it in items if it[2] == ONLY]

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
