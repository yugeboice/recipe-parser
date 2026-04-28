"""Video recipe extractor — downloads XHS video, uses video-analyzer for frames/transcription,
then uses LLM to structure recipe from the analysis."""
import re
import os
import json
import tempfile
import subprocess
from models import Recipe, Ingredient, Step


async def download_video_from_page(url: str, output_dir: str) -> str | None:
    """Use Playwright to find and download the video from a XHS page."""
    try:
        from playwright.async_api import async_playwright
    except ImportError:
        return None

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent="Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15",
            viewport={"width": 390, "height": 844},
            locale="zh-CN",
        )
        page = await context.new_page()

        video_urls = []

        # Intercept network requests to capture video URLs
        async def handle_response(response):
            ct = response.headers.get("content-type", "")
            if "video" in ct or ".mp4" in response.url:
                video_urls.append(response.url)

        page.on("response", handle_response)

        try:
            await page.goto(url, wait_until="domcontentloaded", timeout=20000)
            await page.wait_for_timeout(5000)

            # Also try to find video element in DOM
            video_el = await page.query_selector("video source, video")
            if video_el:
                src = await video_el.get_attribute("src")
                if src and src not in video_urls:
                    video_urls.insert(0, src)

            if not video_urls:
                return None

            # Download first video
            import httpx
            video_path = os.path.join(output_dir, "video.mp4")
            async with httpx.AsyncClient(follow_redirects=True, timeout=60) as client:
                resp = await client.get(video_urls[0])
                if resp.status_code == 200:
                    with open(video_path, "wb") as f:
                        f.write(resp.content)
                    return video_path
        finally:
            await browser.close()

    return None


def parse_recipe_from_analysis(analysis_text: str, title: str = "") -> Recipe:
    """Parse video analysis output into a structured Recipe.

    The analysis_text comes from video-analyzer and contains transcription + frame descriptions.
    We use heuristic parsing to extract recipe info.
    """
    lines = [l.strip() for l in analysis_text.split("\n") if l.strip()]

    ingredients = []
    steps = []

    # Extract from transcription segments
    quantity_pattern = re.compile(
        r"[\d½⅓¼⅔¾]+\s*(g|ml|克|毫升|勺|匙|杯|个|片|段|根|颗|把|适量|少许|大勺|小勺|汤匙|茶匙|斤|两)"
    )

    in_ingredients = False
    in_steps = False
    step_num = 0

    for line in lines:
        lower = line.lower()

        # Section detection
        if any(kw in line for kw in ["食材", "用料", "材料", "配料", "准备", "ingredient"]):
            in_ingredients = True
            in_steps = False
            continue
        if any(kw in line for kw in ["步骤", "做法", "制作", "step", "开始做"]):
            in_ingredients = False
            in_steps = True
            continue

        # Ingredient lines
        if in_ingredients or (not in_steps and quantity_pattern.search(line)):
            parts = re.split(r"[：:\s,，]+", line, maxsplit=1)
            name = parts[0].strip("·•-— []()（）")
            amount = parts[1].strip() if len(parts) > 1 else ""
            if name and len(name) < 20:
                ingredients.append(Ingredient(name=name, amount=amount))
                continue

        # Step-like lines (from transcription or frame descriptions)
        step_match = re.match(r"^[\d①②③④⑤⑥⑦⑧⑨⑩][\.、\)）:：]?\s*", line)
        if step_match or in_steps:
            text = step_match.group(0) if step_match else ""
            text = line[len(text):].strip() if step_match else line
            if text and len(text) > 3:
                step_num += 1
                steps.append(Step(number=step_num, text=text))

    # If nothing structured found, treat transcript lines as steps
    if not steps:
        step_num = 0
        for line in lines:
            if len(line) > 8 and not line.startswith(("#", "Shot", "---", "Frame", "Timestamp")):
                step_num += 1
                steps.append(Step(number=step_num, text=line))
                if step_num >= 15:
                    break

    return Recipe(
        title=title or "视频食谱",
        source_platform="xiaohongshu",
        ingredients=ingredients,
        steps=steps,
    )
