"""Wrap each audio sprite as audio/<name>.js (base64) so pages load it with a <script> tag.
Works from file:// and from the published site alike; run after gen.py."""
import base64, pathlib, sys
out = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parent.parent / "audio"
for mp3 in sorted(out.glob("*.mp3")):     # one file per sprite (English has one per level)
    b64 = base64.b64encode(mp3.read_bytes()).decode()
    (out / f"{mp3.stem}.js").write_text(f'(window.AUDIO_DATA = window.AUDIO_DATA || {{}})["{mp3.stem}"] = "{b64}";\n')
    print(mp3.stem + ".js", len(b64) // 1024, "KB")
