"""Recipe data models and database."""
import sqlite3
import json
import os
from dataclasses import dataclass, field, asdict
from typing import Optional

DB_PATH = os.path.join(os.path.dirname(__file__), "recipes.db")


@dataclass
class Ingredient:
    name: str
    amount: str = ""


@dataclass
class Step:
    number: int
    text: str
    image: str = ""


@dataclass
class Recipe:
    title: str
    cover_image: str = ""
    source_url: str = ""
    source_platform: str = ""  # "xiachufang" or "xiaohongshu"
    ingredients: list[Ingredient] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)
    id: Optional[int] = None

    def to_dict(self):
        d = asdict(self)
        return d


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS recipes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            cover_image TEXT,
            source_url TEXT UNIQUE,
            source_platform TEXT,
            ingredients TEXT,
            steps TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()


def save_recipe(recipe: Recipe) -> int:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        INSERT OR REPLACE INTO recipes (title, cover_image, source_url, source_platform, ingredients, steps)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        recipe.title,
        recipe.cover_image,
        recipe.source_url,
        recipe.source_platform,
        json.dumps([asdict(i) for i in recipe.ingredients], ensure_ascii=False),
        json.dumps([asdict(s) for s in recipe.steps], ensure_ascii=False),
    ))
    conn.commit()
    rid = cur.lastrowid
    conn.close()
    return rid


def get_all_recipes() -> list[dict]:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM recipes ORDER BY created_at DESC").fetchall()
    conn.close()
    results = []
    for r in rows:
        d = dict(r)
        d["ingredients"] = json.loads(d["ingredients"]) if d["ingredients"] else []
        d["steps"] = json.loads(d["steps"]) if d["steps"] else []
        results.append(d)
    return results


def delete_recipe(recipe_id: int):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("DELETE FROM recipes WHERE id = ?", (recipe_id,))
    conn.commit()
    conn.close()
