"""
Smart Librarian - CLI
- Retrieves relevant books using RAG (Chroma + OpenAI embeddings)
- Lets the LLM pick the best recommendation
- Uses function calling to fetch the full summary (get_summary_by_title)
- Optionally performs TTS after responding (see README)
"""

import json
import os
from typing import Dict, Any, List

from openai import OpenAI

from rag.retriever import search_books
from profanity_filter import is_clean
from tools.summary_tool import get_summary_by_title

MODEL = os.environ.get("GPT_MODEL", "gpt-4o-mini")
SYSTEM_PROMPT = (
    "You are Smart Librarian, a helpful assistant that recommends exactly ONE book "
    "based on the user's interests. Use the retrieved CONTEXT and only choose from the "
    "provided titles. After choosing, call the tool get_summary_by_title to fetch a detailed summary."
)

def tool_schema() -> List[Dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "get_summary_by_title",
                "description": "Return a detailed summary for an exact book title.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string", "description": "Exact book title"}
                    },
                    "required": ["title"]
                },
            },
        }
    ]

def main():
    client = OpenAI()

    print("🧠 Smart Librarian (CLI). Type 'exit' to quit.")
    while True:
        user_q = input("\nYou: ").strip()
        if user_q.lower() in {"exit", "quit"}:
            break

        if not is_clean(user_q):
            print("Assistant: Let's keep it respectful. Please rephrase your request without offensive language.")
            continue

        # Retrieve top-k candidates
        hits = search_books(user_q, top_k=3)
        if not hits:
            print("Assistant: I couldn't find anything relevant. Try rephrasing your interests.")
            continue

        # Prepare a compact context for the model
        available_titles = [h["metadata"]["title"] for h in hits]
        context_blocks = []
        for h in hits:
            m = h["metadata"]
            context_blocks.append(
                f"Title: {m['title']}\nAuthor: {m['author']}\nThemes: {', '.join(m['themes'])}\nShort: {m['summary_short']}"
            )
        context_text = "\n\n---\n".join(context_blocks)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_q},
            {"role": "system", "content": f"CONTEXT (top candidates):\n{context_text}\n\nAvailable titles: {available_titles}"},
        ]

        # First call: model should pick a title and call the tool
        resp = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tool_schema(),
            tool_choice="auto",
            temperature=0.2,
        )

        msg = resp.choices[0].message

        # If the model didn't call the tool, try to parse a title from its content
        if not getattr(msg, "tool_calls", None):
            content = msg.content or ""
            # naive parse: look for a known title in the assistant text
            chosen = next((t for t in available_titles if t.lower() in content.lower()), available_titles[0])
            tool_args = {"title": chosen}
            tool_result = get_summary_by_title(**tool_args)
            messages.append(msg)
            messages.append({
                "role": "tool",
                "tool_call_id": "manual_1",
                "name": "get_summary_by_title",
                "content": tool_result,
            })
        else:
            # Execute tool calls returned by the model
            messages.append(msg)  # include the assistant message that requested tool calls
            for call in msg.tool_calls:
                if call.function.name == "get_summary_by_title":
                    args = json.loads(call.function.arguments)
                    tool_result = get_summary_by_title(**args)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": call.id,
                        "name": "get_summary_by_title",
                        "content": tool_result,
                    })

        # Second call: model composes final user-facing message using the tool response
        final = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0.3,
        )
        final_text = final.choices[0].message.content
        print(f"Assistant: {final_text}")

if __name__ == "__main__":
    main()
