# Слово и счёт

Упражнения для памяти и внимания для школьников:

- **Spelling Bee** — 90 английских слов на слух, три уровня. Послушайте слово и введите его по-английски.
- **Так табыш** — 36 кыргызских слов на слух. Введите услышанное слово. Рядом с полем есть кнопки ң, ө, ү.
- **Memory mee** — ментальная арифметика: числа появляются по одному, нужно посчитать в уме. Режимы: только плюс, плюс и минус, с умножением, только умножение, с делением, только деление, все действия.

Сайт работает без сервера и регистрации; рекорды хранятся в браузере.

## Как устроено

- `index.html` — вся страница (разметка, стили, логика).
- `data.js` — списки слов по уровням.
- `audio/*.js` — заранее записанные голоса (base64-mp3) и `audio/manifest.js` с отметками времени.
- `fonts/` — шрифт Golos Text (с кыргызскими буквами).
- `tools/build_pages.py` — собирает сайт для GitHub Pages в `_site/` (добавляет `<!doctype>`, `charset`, `viewport`).
- `tts/gen.py`, `tts/pack.py` — запись слов на локальной видеокарте. Silero English и Meta MMS-TTS (`facebook/mms-tts-kir`, CC-BY-NC) произносят слова, OpenVoice V2 переносит тембр Eugene на английские записи и Айдара на кыргызские.

В каталоге `~/.local/share/spelling-bee-voices` нужны модели Silero `v3_en.pt` и `v5_6_ru.pt`, исходники `OpenVoice/` и конвертер `openvoice-v2/` с файлами `config.json` и `checkpoint.pth`. Путь можно задать через `TTS_VOICE_ASSETS`.

Перезаписать голоса после правки слов:

```sh
python3 -m venv tts/.venv
tts/.venv/bin/pip install torch torchaudio transformers omegaconf numpy
tts/.venv/bin/python tts/gen.py
```

Публикация: каждый push в `main` собирает и выкладывает сайт через GitHub Actions.
