"""小红书 note parser — Playwright + EasyOCR + smart content extraction."""
import re
import io
import asyncio
from models import Recipe, Ingredient, Step

URL_PATTERNS = [
    re.compile(r"xhslink\.com/\S+"),
    re.compile(r"xiaohongshu\.com/(explore|discovery/item)/(\w+)"),
]

_ocr_reader = None

# UI noise that should never appear in recipe content
UI_NOISE = {
    "关注", "已关注", "收藏", "已收藏", "点赞", "已点赞", "分享", "评论",
    "转发", "举报", "登录", "下载", "下载app", "打开app", "小红书",
    "笔记详情", "相关笔记", "你可能还喜欢", "查看更多", "展开",
    "收起", "复制链接", "保存图片", "首页", "发现", "消息", "我",
    "粉丝", "获赞", "关注ta", "发消息", "编辑资料", "设置",
}


def _get_ocr():
    global _ocr_reader
    if _ocr_reader is None:
        import easyocr
        _ocr_reader = easyocr.Reader(["ch_sim", "en"], gpu=False)
    return _ocr_reader


def can_handle(url: str) -> bool:
    return any(p.search(url) for p in URL_PATTERNS)


async def parse(url: str) -> Recipe:
    try:
        from playwright.async_api import async_playwright
    except ImportError:
        raise RuntimeError("playwright required. pip install playwright && python -m playwright install chromium")

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent="Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15",
            viewport={"width": 390, "height": 844},
            locale="zh-CN",
        )
        page = await context.new_page()

        try:
            await page.goto(url, wait_until="domcontentloaded", timeout=20000)
            await page.wait_for_timeout(3000)

            title = await _extract_title(page)
            desc = await _extract_desc(page)
            images = await _extract_images(page)
            cover = images[0] if images else ""

            # OCR images for text on them
            ocr_texts = await _ocr_images(images)

            # Smart parse: use desc as primary, OCR as supplement
            ingredients, steps = _smart_parse(title, desc, ocr_texts, images)

            if not title:
                title = "小红书食谱"

            return Recipe(
                title=title,
                cover_image=cover,
                source_url=url,
                source_platform="xiaohongshu",
                ingredients=ingredients,
                steps=steps,
            )
        finally:
            await browser.close()


async def _extract_title(page) -> str:
    # XHS note title is usually in #detail-title or first prominent text
    for sel in ["#detail-title", "[class*='title'] span", "[class*='title']"]:
        el = await page.query_selector(sel)
        if el:
            text = (await el.inner_text()).strip()
            if text and len(text) > 2 and not _is_noise(text):
                return text
    return ""


async def _extract_desc(page) -> str:
    """Extract the note description/body text only, avoiding UI elements."""
    # Try specific XHS selectors for note body
    for sel in ["#detail-desc .note-text", "#detail-desc", "[class*='desc'] .note-text",
                "[class*='desc']", "[class*='content'] .note-text"]:
        el = await page.query_selector(sel)
        if el:
            text = (await el.inner_text()).strip()
            if len(text) > 10:
                return text

    # Fallback: try to get just the main content area
    el = await page.query_selector("main, article, [role='main']")
    if el:
        return (await el.inner_text()).strip()

    return ""


async def _extract_images(page) -> list[str]:
    imgs = await page.query_selector_all(
        ".swiper-slide img, .carousel img, [class*='image'] img, "
        "[class*='slide'] img, img[src*='xhscdn'], img[src*='sns-webpic']"
    )
    urls = []
    for img in imgs:
        src = await img.get_attribute("src") or await img.get_attribute("data-src") or ""
        if src and ("xhscdn" in src or "sns-webpic" in src) and src not in urls:
            urls.append(src)
    return urls[:20]


async def _ocr_images(image_urls: list[str]) -> list[str]:
    if not image_urls:
        return []
    try:
        import httpx
        from PIL import Image
        import numpy as np
        reader = _get_ocr()
    except ImportError:
        return []

    results = []
    async with httpx.AsyncClient(timeout=15, follow_redirects=True) as client:
        for i, url in enumerate(image_urls[:10]):
            try:
                resp = await client.get(url)
                if resp.status_code != 200:
                    continue
                img = Image.open(io.BytesIO(resp.content)).convert("RGB")
                img_array = np.array(img)
                loop = asyncio.get_event_loop()
                ocr_result = await loop.run_in_executor(
                    None, lambda arr=img_array: reader.readtext(arr, detail=0)
                )
                text = " ".join(ocr_result).strip()
                if text and len(text) > 3:
                    results.append(text)
            except Exception:
                continue
    return results


def _is_noise(text: str) -> bool:
    """Check if text is a UI element or noise."""
    t = text.strip()
    if t in UI_NOISE:
        return True
    if len(t) <= 1:
        return True
    # Pure numbers (like counts)
    if re.match(r"^[\d,\.]+[万kKmM]?$", t):
        return True
    # Time stamps
    if re.match(r"^\d+\s*(分钟|小时|天|周|月|年)前$", t):
        return True
    return False


def _smart_parse(title: str, desc: str, ocr_texts: list[str],
                 images: list[str]) -> tuple[list[Ingredient], list[Step]]:
    """
    Intelligently parse recipe from description text + OCR image texts.

    Strategy:
    1. Clean the description text, remove all UI noise
    2. Look for structured sections (食材/用料, 做法/步骤)
    3. If desc has numbered steps, use those
    4. If desc lacks steps but OCR has them, use OCR
    5. Merge both sources for best result
    """
    ingredients = []
    steps = []

    # --- Clean description text ---
    desc_lines = _clean_lines(desc)

    # --- Try to find ingredients from description ---
    ingredients = _extract_ingredients(desc_lines)

    # --- Try to find steps from description ---
    steps = _extract_steps(desc_lines, images)

    # --- If no steps from desc, try OCR texts ---
    if not steps and ocr_texts:
        ocr_combined = "\n".join(ocr_texts)
        ocr_lines = _clean_lines(ocr_combined)

        # Also try to find ingredients from OCR if none found yet
        if not ingredients:
            ingredients = _extract_ingredients(ocr_lines)

        steps = _extract_steps(ocr_lines, images)

    # --- If still no steps, use OCR texts as-is per image ---
    if not steps and ocr_texts:
        for i, text in enumerate(ocr_texts):
            clean = _clean_single(text)
            if clean and len(clean) > 5:
                steps.append(Step(
                    number=i + 1,
                    text=clean,
                    image=images[i] if i < len(images) else ""
                ))

    # --- Last resort: split desc into paragraphs as steps ---
    if not steps and desc_lines:
        step_num = 0
        for line in desc_lines:
            if len(line) > 8 and not _is_noise(line):
                step_num += 1
                steps.append(Step(number=step_num, text=line))
                if step_num >= 12:
                    break

    # If no ingredients found, infer from steps text
    if not ingredients and steps:
        ingredients = _infer_ingredients(steps)

    return ingredients, steps


# Common Chinese cooking ingredients for inference
KNOWN_INGREDIENTS = [
    # Vegetables
    "杏鲍菇", "番茄", "西红柿", "上海青", "青菜", "小白菜", "大白菜", "白菜",
    "土豆", "洋葱", "胡萝卜", "红萝卜", "黄瓜", "茄子", "豆角", "四季豆",
    "西兰花", "花菜", "菜花", "芹菜", "韭菜", "菠菜", "生菜", "莴笋",
    "蘑菇", "香菇", "金针菇", "平菇", "木耳", "银耳", "豆芽", "藕", "莲藕",
    "南瓜", "冬瓜", "丝瓜", "苦瓜", "秋葵", "玉米", "毛豆", "豌豆",
    "辣椒", "青椒", "红椒", "尖椒", "小米椒", "彩椒", "大蒜", "蒜",
    "生姜", "姜", "葱", "大葱", "小葱", "香葱", "洋葱",
    "西芹", "芦笋", "山药", "紫薯", "红薯", "芋头",
    # Proteins
    "鸡蛋", "蛋", "鸡胸肉", "鸡腿", "鸡翅", "鸡肉", "鸡",
    "猪肉", "五花肉", "排骨", "肉末", "肉馅", "里脊", "肉丝", "肉片",
    "牛肉", "牛腩", "肥牛", "牛排",
    "虾", "虾仁", "大虾", "基围虾", "鱼", "鱼片", "三文鱼", "鲈鱼", "带鱼",
    "豆腐", "嫩豆腐", "老豆腐", "豆腐皮", "腐竹", "豆干",
    "培根", "香肠", "火腿", "午餐肉",
    # Staples
    "米饭", "米", "面条", "面", "挂面", "意面", "年糕", "粉丝", "粉条",
    "饺子皮", "馄饨皮", "蛋挞皮", "吐司", "面包",
    # Seasonings
    "盐", "糖", "白糖", "冰糖", "红糖", "酱油", "生抽", "老抽",
    "醋", "料酒", "蚝油", "豆瓣酱", "番茄酱", "甜面酱", "辣椒酱",
    "胡椒粉", "花椒", "八角", "桂皮", "香叶", "五香粉", "十三香",
    "淀粉", "玉米淀粉", "面粉", "黄油", "橄榄油", "芝麻油", "香油",
    "芝麻", "花生", "腰果", "核桃",
    "牛奶", "奶油", "芝士", "奶酪", "炼乳",
    # Fruits (used in cooking)
    "芒果", "柠檬", "苹果", "菠萝", "椰浆",
]


def _infer_ingredients(steps: list[Step]) -> list[Ingredient]:
    """Infer ingredients from step text by matching known ingredient names."""
    all_text = " ".join(s.text for s in steps)
    found = []
    seen_names = set()

    # Sort by length descending so longer names match first
    sorted_ingredients = sorted(KNOWN_INGREDIENTS, key=len, reverse=True)

    for name in sorted_ingredients:
        if name in all_text and name not in seen_names:
            # Skip if a longer name already covers this one
            if any(name in existing for existing in seen_names):
                continue
            seen_names.add(name)
            found.append(Ingredient(name=name, amount=""))

    return found


def _clean_lines(text: str) -> list[str]:
    """Split text into lines and remove noise."""
    lines = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if _is_noise(line):
            continue
        # Remove lines that are just emojis
        if re.match(r"^[\U0001F300-\U0001FAFF\s]+$", line):
            continue
        lines.append(line)
    return lines


def _clean_single(text: str) -> str:
    """Clean a single text string of noise words."""
    # Remove common XHS watermark text
    for noise in ["小红书", "可可mom", "收藏", "关注", "点赞"]:
        text = text.replace(noise, "")
    return text.strip()


def _extract_ingredients(lines: list[str]) -> list[Ingredient]:
    """Extract ingredients from text lines."""
    ingredients = []
    quantity_pattern = re.compile(
        r"[\d½⅓¼⅔¾]+\s*(g|ml|克|毫升|勺|匙|杯|个|片|段|根|颗|把|适量|少许|大勺|小勺|汤匙|茶匙|斤|两|块|条|瓣|袋|包|盒|罐|瓶|碗|滴)"
    )

    in_section = False
    for line in lines:
        # Section header
        if any(kw in line for kw in ["食材", "用料", "材料", "配料"]):
            in_section = True
            continue
        if any(kw in line for kw in ["步骤", "做法", "制作"]):
            in_section = False
            continue

        if in_section or quantity_pattern.search(line) or "适量" in line or "少许" in line:
            # Try to split "鸡蛋 2个" or "鸡蛋：2个" or "鸡蛋2个"
            m = re.match(r"^[·•\-—\s]*(.+?)\s*[：:]\s*(.+)$", line)
            if m:
                name, amount = m.group(1).strip(), m.group(2).strip()
            else:
                m2 = re.match(r"^[·•\-—\s]*(.+?)\s+(\d[\d\.]*\s*(?:g|ml|克|毫升|勺|匙|杯|个|片|段|根|颗|把|适量|少许|大勺|小勺|汤匙|茶匙|斤|两|块|条|瓣|袋|包|盒|罐|瓶|碗|滴).*)$", line)
                if m2:
                    name, amount = m2.group(1).strip(), m2.group(2).strip()
                else:
                    name = line.strip("·•-— ")
                    amount = ""

            if name and len(name) < 20 and not _is_noise(name):
                ingredients.append(Ingredient(name=name, amount=amount))

    return ingredients


def _extract_steps(lines: list[str], images: list[str]) -> list[Step]:
    """Extract cooking steps from text lines."""
    steps = []
    step_pattern = re.compile(r"^[\d①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮][\.、\)）:：]?\s*")

    in_section = False
    step_num = 0

    for line in lines:
        if any(kw in line for kw in ["步骤", "做法", "制作", "开始"]):
            in_section = True
            continue
        if any(kw in line for kw in ["小贴士", "tips", "注意", "温馨提示"]):
            break

        has_step_prefix = step_pattern.match(line)

        if has_step_prefix or (in_section and len(line) > 5):
            text = step_pattern.sub("", line).strip() if has_step_prefix else line
            if text and len(text) > 3 and not _is_noise(text):
                step_num += 1
                img = images[step_num] if step_num < len(images) else ""
                steps.append(Step(number=step_num, text=text, image=img))
                in_section = True

    return steps
