"""
Simple semantic retriever over the Chroma collection.
- Embeds the user query using OpenAI text-embedding-3-small
- Queries Chroma for top-k similar documents
"""

import os
from typing import List, Dict, Any
from openai import OpenAI
import chromadb
from chromadb.config import Settings

CHROMA_PATH = os.environ.get("CHROMA_PATH", "./chroma")
COLLECTION_NAME = os.environ.get("COLLECTION_NAME", "book_summaries")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "text-embedding-3-small")

client = OpenAI()
vectordb = chromadb.PersistentClient(path=CHROMA_PATH, settings=Settings(anonymized_telemetry=False))
collection = vectordb.get_or_create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})

def search_books(query: str, top_k: int = 3) -> List[Dict[str, Any]]:
    emb = client.embeddings.create(model=EMBED_MODEL, input=query).data[0].embedding
    results = collection.query(query_embeddings=[emb], n_results=top_k, include=["documents", "metadatas", "distances", "embeddings", "uris"])
    items = []
    # Normalize result structure
    for i in range(len(results["ids"][0])):
        meta = results["metadatas"][0][i]
        items.append({
            "score": 1 - float(results["distances"][0][i]) if results.get("distances") else None,  # cosine similarity proxy
            "document": results["documents"][0][i],
            "metadata": meta,
        })
    return items
