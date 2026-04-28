# Recipe Parser

A web app that extracts structured recipes from **Xiaohongshu** and **Xiachufang** links.

Paste a link → get a clean recipe card with title, cover image, ingredients, and step-by-step instructions.

## Features

- **Xiachufang** — Direct HTML parsing (server-side rendered)
- **Xiaohongshu image notes** — Playwright browser automation + EasyOCR for text-on-image extraction
- **Xiaohongshu video notes** — Video download + FFmpeg frame extraction + Whisper transcription
- **Mobile-friendly UI** — Responsive single-page app, works great on phones
- **Recipe history** — SQLite storage, browse and delete saved recipes

## Supported Link Formats

| Platform | Format |
|----------|--------|
| Xiachufang | `https://www.xiachufang.com/recipe/123456/` |
| Xiaohongshu (short) | `https://xhslink.com/a/XXXXX` |
| Xiaohongshu (full) | `https://www.xiaohongshu.com/explore/xxxx` |

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Install Playwright browser (for Xiaohongshu)
python -m playwright install chromium

# Run
python main.py
```

Open `http://localhost:8080` in your browser.

For mobile access on the same Wi-Fi: `http://<your-ip>:8080`

## Optional Dependencies

| Package | Purpose |
|---------|---------|
| `easyocr` | OCR for text on Xiaohongshu images |
| `playwright` | Xiaohongshu page scraping |
| `ffmpeg` (system) | Video frame extraction |
| `openai-whisper` | Video audio transcription |

## Tech Stack

- **Backend**: Python, FastAPI, SQLite
- **Xiachufang parser**: requests + BeautifulSoup
- **Xiaohongshu parser**: Playwright + EasyOCR
- **Frontend**: Single-file HTML, vanilla JS

## API

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/parse` | Parse a recipe URL. Body: `{"url": "..."}` |
| GET | `/api/recipes` | List all saved recipes |
| DELETE | `/api/recipes/{id}` | Delete a recipe |

## License

MIT
