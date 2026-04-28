"""FastAPI backend for Recipe Parser."""
import os
import sys
import re
import asyncio
import tempfile

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel

# Add project to path
sys.path.insert(0, os.path.dirname(__file__))

from models import Recipe, Ingredient, Step, init_db, save_recipe, get_all_recipes, delete_recipe
import parser_xiachufang
import parser_xiaohongshu
import video_extractor

app = FastAPI(title="食谱解析器")
init_db()


class ParseRequest(BaseModel):
    url: str


class ParseResponse(BaseModel):
    success: bool
    recipe: dict | None = None
    error: str | None = None
    video_analysis: str | None = None


def extract_url(text: str) -> str:
    """Extract URL from share text (XHS share messages contain extra text)."""
    m = re.search(r'https?://\S+', text)
    return m.group(0).rstrip('，。！？') if m else text.strip()


@app.post("/api/parse", response_model=ParseResponse)
async def parse_recipe(req: ParseRequest):
    url = extract_url(req.url)

    try:
        if parser_xiachufang.can_handle(url):
            recipe = parser_xiachufang.parse(url)
            rid = save_recipe(recipe)
            recipe.id = rid
            return ParseResponse(success=True, recipe=recipe.to_dict())

        elif parser_xiaohongshu.can_handle(url):
            # First try as video note
            recipe = await _try_video_parse(url)
            if recipe is None:
                # Fall back to image/text note
                recipe = await parser_xiaohongshu.parse(url)

            rid = save_recipe(recipe)
            recipe.id = rid
            return ParseResponse(success=True, recipe=recipe.to_dict())

        else:
            return ParseResponse(success=False, error="不支持的链接格式。目前支持下厨房和小红书链接。")

    except Exception as e:
        return ParseResponse(success=False, error=str(e))


async def _try_video_parse(url: str) -> Recipe | None:
    """Attempt to parse URL as a video note. Returns None if not a video."""
    try:
        with tempfile.TemporaryDirectory(prefix="recipe_video_") as tmpdir:
            video_path = await video_extractor.download_video_from_page(url, tmpdir)
            if not video_path or not os.path.exists(video_path):
                return None

            # Use subprocess to call video analysis (ffmpeg + whisper)
            # This is a simplified version — in production, integrate with video-analyzer MCP
            analysis_text = await _analyze_video_local(video_path, tmpdir)
            if not analysis_text:
                return None

            recipe = video_extractor.parse_recipe_from_analysis(analysis_text)
            recipe.source_url = url
            recipe.source_platform = "xiaohongshu"
            return recipe
    except Exception:
        return None


async def _analyze_video_local(video_path: str, tmpdir: str) -> str | None:
    """Analyze video locally using ffmpeg for frames + whisper for transcription."""
    results = []

    # Extract frames at 1fps
    frames_dir = os.path.join(tmpdir, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    try:
        proc = await asyncio.create_subprocess_exec(
            "ffmpeg", "-i", video_path, "-vf", "fps=0.5", "-q:v", "2",
            os.path.join(frames_dir, "frame_%04d.jpg"),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        await proc.wait()
    except FileNotFoundError:
        pass  # ffmpeg not available

    # Extract audio and transcribe with whisper
    audio_path = os.path.join(tmpdir, "audio.wav")
    try:
        proc = await asyncio.create_subprocess_exec(
            "ffmpeg", "-i", video_path, "-vn", "-acodec", "pcm_s16le",
            "-ar", "16000", "-ac", "1", audio_path,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        await proc.wait()

        if os.path.exists(audio_path):
            # Try whisper transcription
            try:
                import whisper
                model = whisper.load_model("base")
                result = model.transcribe(audio_path, language="zh")
                for seg in result.get("segments", []):
                    results.append(seg.get("text", ""))
            except ImportError:
                # Whisper not available, skip transcription
                results.append("[音频转录需要安装 whisper: pip install openai-whisper]")
    except FileNotFoundError:
        results.append("[视频处理需要安装 ffmpeg]")

    return "\n".join(results) if results else None


@app.get("/api/recipes")
async def list_recipes():
    return get_all_recipes()


@app.delete("/api/recipes/{recipe_id}")
async def remove_recipe(recipe_id: int):
    delete_recipe(recipe_id)
    return {"success": True}


@app.get("/", response_class=HTMLResponse)
async def index():
    return FileResponse(os.path.join(os.path.dirname(__file__), "index.html"))


if __name__ == "__main__":
    import uvicorn
    print("\n[Recipe Parser] Started!")
    print("Mobile: http://<your-ip>:8080")
    print("Local:  http://localhost:8080\n")
    uvicorn.run(app, host="0.0.0.0", port=8080)
