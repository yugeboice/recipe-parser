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

    # If no ingredients found, infer from all available text
    if not ingredients:
        all_text_for_inference = desc + "\n" + "\n".join(ocr_texts)
        ingredients = _infer_ingredients_from_text(all_text_for_inference)

    # Check if "steps" are actually descriptive copy, not real cooking steps
    if steps and _are_descriptive_copy(steps):
        steps = []

    # If no real steps, try OCR image texts as steps
    if not steps and ocr_texts:
        steps = _extract_steps_from_ocr(ocr_texts, images)

    # If still no steps, generate basic steps from title + ingredients
    if not steps and (title or ingredients):
        steps = _generate_basic_steps(title, ingredients)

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


def _infer_ingredients_from_text(text: str) -> list[Ingredient]:
    """Infer ingredients from any text by matching known ingredient names."""
    found = []
    seen_names = set()
    sorted_ingredients = sorted(KNOWN_INGREDIENTS, key=len, reverse=True)

    for name in sorted_ingredients:
        if name in text and name not in seen_names:
            if any(name in existing for existing in seen_names):
                continue
            seen_names.add(name)
            found.append(Ingredient(name=name, amount=""))

    return found


# Descriptive copy patterns — these indicate marketing text, not cooking steps
COPY_PATTERNS = [
    re.compile(r"(绝了|神了|yyds|好吃到|太好吃|巨好吃|超好吃|真的绝|必须试)"),
    re.compile(r"(一口下去|吸饱了|满足|幸福感|治愈|上头|上瘾|停不下来)"),
    re.compile(r"(懒人必备|减脂|低卡|高蛋白|健康|营养|瘦|掉秤)"),
    re.compile(r"(姐妹|宝子|家人们|集美|宝宝|uu)"),
    re.compile(r"(鲜掉眉毛|好吃哭|绝绝子|无敌|炸裂|封神|天花板)"),
    re.compile(r"(分钟搞定|手残党|零失败|新手|小白|简单)"),
    re.compile(r"#\S+#?\S*"),  # hashtags
]


def _are_descriptive_copy(steps: list[Step]) -> bool:
    """Check if the extracted 'steps' are actually descriptive marketing copy."""
    if not steps:
        return False

    copy_count = 0
    action_verbs = ["切", "炒", "煮", "蒸", "烤", "煎", "焖", "炖", "拌",
                     "加入", "放入", "倒入", "搅拌", "翻炒", "大火", "小火",
                     "分钟", "预热", "腌制", "焯水", "过油", "调味", "出锅",
                     "下锅", "起锅", "盛出", "装盘", "撒上", "淋上", "打散"]

    for step in steps:
        text = step.text
        has_action = any(v in text for v in action_verbs)
        has_copy = any(p.search(text) for p in COPY_PATTERNS)

        if has_copy and not has_action:
            copy_count += 1

    # If more than half the "steps" look like copy, they're not real steps
    return copy_count > len(steps) * 0.5


def _extract_steps_from_ocr(ocr_texts: list[str], images: list[str]) -> list[Step]:
    """Try to extract real cooking steps from OCR text on images."""
    steps = []
    step_num = 0
    action_verbs = ["切", "炒", "煮", "蒸", "烤", "煎", "焖", "炖", "拌",
                     "加入", "放入", "倒入", "搅拌", "翻炒", "大火", "小火",
                     "分钟", "预热", "腌制", "焯水", "调味", "出锅", "下锅",
                     "盛出", "打散", "搅匀", "淋上", "撒上", "铺上"]

    for i, text in enumerate(ocr_texts):
        # Clean OCR text
        text = _clean_single(text)
        if not text or len(text) < 4:
            continue

        # Split by sentences if OCR captured multiple lines in one image
        sentences = re.split(r"[。！？\n]+", text)
        for sent in sentences:
            sent = sent.strip()
            if not sent or len(sent) < 4:
                continue
            if _is_noise(sent):
                continue
            # Check if this looks like a cooking instruction
            has_action = any(v in sent for v in action_verbs)
            has_copy = any(p.search(sent) for p in COPY_PATTERNS)
            if has_action and not has_copy:
                step_num += 1
                img = images[i] if i < len(images) else ""
                steps.append(Step(number=step_num, text=sent, image=img))

    return steps


def _generate_basic_steps(title: str, ingredients: list[Ingredient]) -> list[Step]:
    """Generate reasonable basic cooking steps from title and ingredients."""
    steps = []
    step_num = 0

    # Categorize ingredients
    vegs = []
    proteins = []
    seasonings = []

    veg_names = {"杏鲍菇", "番茄", "西红柿", "上海青", "青菜", "土豆", "洋葱",
                 "胡萝卜", "黄瓜", "茄子", "西兰花", "菠菜", "生菜", "蘑菇",
                 "香菇", "金针菇", "木耳", "南瓜", "冬瓜", "丝瓜", "玉米",
                 "辣椒", "青椒", "白菜", "芹菜", "韭菜", "豆芽", "藕", "山药",
                 "秋葵", "豆角", "四季豆", "花菜", "莴笋", "芦笋", "红薯"}
    protein_names = {"鸡蛋", "鸡肉", "鸡胸肉", "鸡腿", "猪肉", "五花肉", "排骨",
                     "牛肉", "牛腩", "肥牛", "虾", "虾仁", "鱼", "豆腐", "培根",
                     "肉末", "肉丝", "里脊", "鸡翅", "午餐肉", "香肠"}

    for ing in ingredients:
        if ing.name in veg_names:
            vegs.append(ing.name)
        elif ing.name in protein_names:
            proteins.append(ing.name)
        else:
            seasonings.append(ing.name)

    # Generate steps
    all_main = vegs + proteins
    if all_main:
        step_num += 1
        steps.append(Step(number=step_num,
                          text=f"准备食材：将{'、'.join(all_main)}洗净切好备用"))

    if proteins:
        for p in proteins:
            if p == "鸡蛋":
                step_num += 1
                steps.append(Step(number=step_num, text="鸡蛋打散，加少许盐搅匀"))
            elif p in ("虾", "虾仁"):
                step_num += 1
                steps.append(Step(number=step_num, text=f"{p}去壳去虾线，清洗干净"))

    step_num += 1
    steps.append(Step(number=step_num, text="锅中加油烧热"))

    if proteins:
        prot_str = "、".join(proteins)
        step_num += 1
        steps.append(Step(number=step_num, text=f"先将{prot_str}下锅炒至变色，盛出备用"))

    if vegs:
        veg_str = "、".join(vegs)
        step_num += 1
        steps.append(Step(number=step_num, text=f"锅中加油，放入{veg_str}翻炒"))

    if proteins and vegs:
        step_num += 1
        steps.append(Step(number=step_num, text="将之前炒好的食材倒回锅中一起翻炒均匀"))

    if seasonings:
        sea_str = "、".join(s for s in seasonings if s not in ("油", "水"))
        if sea_str:
            step_num += 1
            steps.append(Step(number=step_num, text=f"加入{sea_str}调味，翻炒均匀"))

    step_num += 1
    steps.append(Step(number=step_num, text="出锅装盘即可"))

    # Add note that these are AI-generated
    if steps:
        steps[-1] = Step(number=steps[-1].number,
                         text=steps[-1].text + "（注：步骤为根据食材自动推断，仅供参考）")

    return steps


def _clean_lines(text: str) -> list[str]:
    """Split text into lines and remove noise."""
    lines = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if _is_noise(line):
            continue
        # Remove hashtag lines entirely
        if line.startswith("#") or re.match(r"^#\S+", line):
            continue
        # Remove lines that are mostly hashtags
        if line.count("#") >= 2:
            continue
        # Strip all emojis from text (replace with empty)
        line = _strip_emojis(line)
        # Remove lines that became empty after emoji removal
        if not line or len(line.strip()) < 2:
            continue
        lines.append(line)
    return lines


def _strip_emojis(text: str) -> str:
    """Remove emoji characters that may render as boxes."""
    # Remove common emoji ranges
    emoji_pattern = re.compile(
        "["
        "\U0001F300-\U0001FAFF"  # Misc symbols, emoticons, etc
        "\U00002702-\U000027B0"  # Dingbats
        "\U0000FE00-\U0000FE0F"  # Variation selectors
        "\U0000200D"             # Zero width joiner
        "\U00002600-\U000026FF"  # Misc symbols
        "\U0000FFF0-\U0000FFFF"  # Specials
        "\U00010000-\U0001F9FF"  # Extended
        "]+", flags=re.UNICODE
    )
    return emoji_pattern.sub("", text).strip()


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
            text = _strip_emojis(text)
            if text and len(text) > 3 and not _is_noise(text):
                # Skip hashtag lines
                if text.startswith("#") or text.count("#") >= 2:
                    continue
                step_num += 1
                img = images[step_num] if step_num < len(images) else ""
                steps.append(Step(number=step_num, text=text, image=img))
                in_section = True

    return steps
