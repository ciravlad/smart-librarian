"""
Build and (re)populate a ChromaDB vector store with book summaries.
- Uses OpenAI text-embedding-3-small for embeddings.
- Stores title, author, themes, summary_short, summary_full as metadata.
"""

import json
import os
from typing import List, Dict, Any

import chromadb
from chromadb.config import Settings
from openai import OpenAI

CHROMA_PATH = os.environ.get("CHROMA_PATH", "./chroma")
COLLECTION_NAME = os.environ.get("COLLECTION_NAME", "book_summaries")
DATA_PATH = os.environ.get("DATA_PATH", "./data/book_summaries.json")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "text-embedding-3-small")

def load_books(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def build_vector_store() -> None:
    # Initialize clients
    client = OpenAI()  # requires OPENAI_API_KEY env var
    vectordb = chromadb.PersistentClient(path=CHROMA_PATH, settings=Settings(anonymized_telemetry=False))
    collection = vectordb.get_or_create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})

    books = load_books(DATA_PATH)

    # Purge existing docs for idempotency
    try:
        existing = collection.get()
        if existing and existing.get("ids"):
            collection.delete(ids=existing["ids"])
    except Exception:
        pass

    ids, embeddings, documents, metadatas = [], [], [], []
    for i, b in enumerate(books):
        # Craft the text we will embed for retrieval
        text = (
            f"Title: {b['title']}
"
            f"Author: {b['author']}
"
            f"Themes: {', '.join(b['themes'])}
"
            f"Short: {b['summary_short']}"
        )
        emb = client.embeddings.create(model=EMBED_MODEL, input=text).data[0].embedding
        ids.append(f"book_{i}")
        embeddings.append(emb)
        documents.append(text)
        metadatas.append({
            "title": b["title"],
            "author": b["author"],
            "themes": b["themes"],
            "summary_short": b["summary_short"],
            "summary_full": b["summary_full"],
        })

    collection.add(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)
    print(f"Loaded {len(ids)} books into Chroma collection '{COLLECTION_NAME}' at {CHROMA_PATH}")

if __name__ == "__main__":
    build_vector_store()
