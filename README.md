# 📚 Smart Librarian — GPT + RAG + Tool Calling

An end‑to‑end reference solution that recommends books based on user interests using **OpenAI GPT + RAG (ChromaDB)** and then augments the answer with a **detailed summary** via a separate **tool** (`get_summary_by_title`).

> Built to satisfy the *Smart Librarian* assignment requirements.

---

## ✨ What’s inside

- **RAG** over a local **ChromaDB** collection populated from `data/book_summaries.json`.
- **OpenAI embeddings** (`text-embedding-3-small`) for semantic search.
- **Chat Orchestration** that:
  1) retrieves top‑k candidate books,
  2) asks GPT to pick one of the provided titles,
  3) uses **function calling** to fetch the long summary,
  4) composes a conversational answer.
- **CLI app** (`app_cli.py`) and **Streamlit UI** (`app_streamlit.py`).
- **Optional**: profanity filter, text‑to‑speech, image generation.
- Deliverables include a Markdown file with >10 books: `data/book_summaries.md`.

---

## 🧱 Project structure

```
smart-librarian/
├── app_cli.py
├── app_streamlit.py              # optional UI
├── profanity_filter.py           # optional prefilter
├── tts.py                        # optional TTS
├── stt.py                        # optional STT (not used by default)
├── image_gen.py                  # optional cover generation
├── rag/
│   ├── ingest.py                 # builds Chroma collection
│   └── retriever.py              # semantic search
├── tools/
│   └── summary_tool.py           # get_summary_by_title(title)
├── data/
│   ├── book_summaries.json       # 12 curated books w/ themes + long/short summaries
│   └── book_summaries.md         # Markdown view (3–5 line short summaries)
└── requirements.txt
```

---

## 🚀 Setup & Run (step‑by‑step)

1. **Python env**
   ```bash
   python -m venv .venv && source .venv/bin/activate  # (Windows) .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **API key**
   ```bash
   export OPENAI_API_KEY=sk-...   # (Windows) setx OPENAI_API_KEY "sk-..."
   ```

3. **Ingest data into Chroma**
   ```bash
   python -m rag.ingest
   ```
   - Uses `text-embedding-3-small` to embed each entry and stores them in a persistent Chroma DB at `./chroma`.

4. **Run CLI**
   ```bash
   python app_cli.py
   ```

5. **Run Streamlit (optional)**
   ```bash
   streamlit run app_streamlit.py
   ```

> Environment variables you can tweak:
>
> - `GPT_MODEL` (default `gpt-4o-mini`), `EMBED_MODEL` (default `text-embedding-3-small`)
> - `CHROMA_PATH`, `COLLECTION_NAME`, `DATA_PATH`

---

## 🛠️ How it works (like you’re my intern)

### 1) Data & format
We keep a small curated dataset in `data/book_summaries.json`. Each item has:
- `title`, `author`
- `themes` (list like `["friendship", "magic"]`) so queries like *“prietenie și magie”* hit the right vectors
- `summary_short` (3–5 lines) and `summary_full` (detailed text)

The file `data/book_summaries.md` mirrors the short summaries in the format requested by the assignment.

### 2) Vector store (ChromaDB)
`rag/ingest.py` loads the JSON and builds an index:
- Generates embeddings with `text-embedding-3-small`
- Adds documents to Chroma with metadata (title, themes, etc.)
- You run it once or whenever you update the dataset.

### 3) Retrieval (semantic search)
`rag/retriever.py` embeds the **user query** and queries the collection for the top‑k matches. We return the `metadata` so the chat step knows the **exact, allowed titles** to pick from.

### 4) Chat + Tool calling
`app_cli.py` / `app_streamlit.py`:
- Create a compact **CONTEXT** block from the top‑k documents.
- Ask GPT to **choose exactly one** from `Available titles: [...]`.
- Provide a **tool schema** for `get_summary_by_title(title: string)`.
- The model calls the tool → we execute `tools/summary_tool.py` locally → we supply its output back to the model.
- We then ask GPT to compose the final natural response that includes the recommendation and the detailed summary.

### 5) Optional features
- **Profanity filter** (pre‑check before calling GPT)
- **TTS**: Convert the final answer to `answer.mp3` (`tts.py`)
- **Image generation**: Generate a representative cover (`image_gen.py`)
- **STT**: Helper for transcription if you want to build a voice mode

---

## ✅ Mapping to Assignment Requirements

- **10+ books in a summaries DB** → `data/book_summaries.md` and `.json` contain 12 entries with themes and 3–5 line summaries.  
- **Load into ChromaDB (not OpenAI vector store)** → `rag/ingest.py` builds a **Chroma** collection with **OpenAI embeddings** (`text-embedding-3-small`).  
- **Retriever for semantic search** → `rag/retriever.py` does dense retrieval by embedding the query.  
- **Chatbot that answers conversationally** → `app_cli.py` (and `app_streamlit.py`) orchestrate retrieval + GPT and produce a friendly response.  
- **Add a tool `get_summary_by_title(title)`** → Implemented in `tools/summary_tool.py` and **registered as a function‑calling tool** in both apps. The model calls it after making a recommendation.  
- **(Optional) Bad language filter** → `profanity_filter.py`.  
- **(Optional) Text‑to‑Speech** → `tts.py` creates an MP3 from the final answer.  
- **(Optional) Speech‑to‑Text** → `stt.py` helper provided.  
- **(Optional) Image generation** → `image_gen.py` creates a cover‑style image.  
- **Deliverables** → Source code + data + README + examples.

**Example questions to test:**
- “Vreau o carte despre libertate și control social.”  
- “Ce‑mi recomanzi dacă iubesc poveștile fantastice?”  
- “Ce este 1984?”

---

## 🔍 Notes & Tips (Mentor guidance)

- Tune `top_k` in `search_books` (3–5 is usually good for small corpora).  
- If the model ever recommends a title not in the retrieved list, tighten the prompt: *“Choose one **only** from Available titles.”*  
- For larger datasets, consider: chunking, metadata filters, reranking, and evaluation harnesses.
- Keep an eye on costs: embeddings are created once during ingestion; chat calls are per interaction.

---

## 🧪 Troubleshooting

- **No results?** Rephrase the query or add more books/themes.  
- **Chroma errors?** Delete the `./chroma` folder and run `python -m rag.ingest` again.  
- **API errors?** Ensure `OPENAI_API_KEY` is set and your org/project has access to the selected models.

---

## 📄 License
For educational use.
