"""下厨房 recipe parser."""
import re
import requests
from bs4 import BeautifulSoup
from models import Recipe, Ingredient, Step

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Referer": "https://www.xiachufang.com/",
    "Accept-Language": "zh-CN,zh;q=0.9",
}

URL_PATTERN = re.compile(r"xiachufang\.com/recipe/(\d+)")


def can_handle(url: str) -> bool:
    return bool(URL_PATTERN.search(url))


def extract_recipe_id(url: str) -> str:
    m = URL_PATTERN.search(url)
    return m.group(1) if m else ""


def parse(url: str) -> Recipe:
    recipe_id = extract_recipe_id(url)
    if not recipe_id:
        raise ValueError(f"Invalid xiachufang URL: {url}")

    canonical = f"https://www.xiachufang.com/recipe/{recipe_id}/"
    resp = requests.get(canonical, headers=HEADERS, timeout=15)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.content, "html.parser", from_encoding="utf-8")

    # Title
    title_el = soup.select_one("h1.page-title")
    title = title_el.get_text(strip=True) if title_el else "未知菜谱"

    # Cover image
    cover = ""
    cover_el = soup.select_one(".recipe-show .cover img")
    if not cover_el:
        cover_el = soup.select_one(".recipe-show image") or soup.select_one("img.recipe-cover")
    if cover_el:
        cover = cover_el.get("src", "") or cover_el.get("data-src", "")

    # Ingredients: td.name + td.unit pairs
    ingredients = []
    for tr in soup.select(".ings table tr"):
        name_td = tr.select_one("td.name")
        unit_td = tr.select_one("td.unit")
        if name_td:
            name = name_td.get_text(strip=True)
            amount = unit_td.get_text(strip=True) if unit_td else ""
            if name:
                ingredients.append(Ingredient(name=name, amount=amount))

    # Steps: .steps ol li.container with p.text + img
    steps = []
    for i, li in enumerate(soup.select(".steps ol li.container"), 1):
        text_el = li.select_one("p.text")
        img_el = li.select_one("img")
        text = text_el.get_text(strip=True) if text_el else ""
        img = ""
        if img_el:
            img = img_el.get("src", "") or img_el.get("data-src", "")
        if text:
            steps.append(Step(number=i, text=text, image=img))

    return Recipe(
        title=title,
        cover_image=cover,
        source_url=canonical,
        source_platform="xiachufang",
        ingredients=ingredients,
        steps=steps,
    )
