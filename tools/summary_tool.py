"""
Local tool to get a detailed summary for an exact book title.
Backed by the same JSON used for the vector store.
"""

import json
import os
from typing import Optional

DATA_PATH = os.environ.get("DATA_PATH", "./data/book_summaries.json")

def get_summary_by_title(title: str) -> str:
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        books = json.load(f)
    by_title = {b["title"]: b for b in books}
    if title in by_title:
        return by_title[title]["summary_full"]
    # fallback: try case-insensitive match
    lower = {k.lower(): v for k, v in by_title.items()}
    if title.lower() in lower:
        return lower[title.lower()]["summary_full"]
    return "I couldn't find a detailed summary for that title."
