"""Build the GitHub Pages site into _site/.

index.html is written as page content (no <html>/<head>), the way Claude artifacts expect it.
For a standalone site it needs a real document around it: doctype, charset and, most importantly,
the viewport meta so phones render it at device width. This script adds that and copies the assets.
"""
import pathlib, shutil

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "_site"

HEAD = """<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="description" content="Слово и счёт — упражнения для памяти и внимания: Spelling Bee на английском, Так табыш на кыргызском и ментальная арифметика.">
<meta name="theme-color" content="#F2F2F2">
</head>
<body>
"""
TAIL = "\n</body>\n</html>\n"

def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    page = (ROOT / "index.html").read_text(encoding="utf-8")
    # the page starts with <title>, metas and the icon link; those belong in <head>
    cut = page.index("<style>")
    head_bits, body = page[:cut].strip(), page[cut:]
    html = HEAD.replace("</head>", head_bits + "\n</head>") + body + TAIL
    (OUT / "index.html").write_text(html, encoding="utf-8")
    shutil.copy2(ROOT / "data.js", OUT / "data.js")
    shutil.copytree(ROOT / "fonts", OUT / "fonts", ignore=shutil.ignore_patterns("*.css"))
    (OUT / "audio").mkdir()
    for f in (ROOT / "audio").glob("*.js"):
        shutil.copy2(f, OUT / "audio" / f.name)
    (OUT / ".nojekyll").write_text("")
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"built {OUT} ({size / 1e6:.1f} MB)")

if __name__ == "__main__":
    main()
