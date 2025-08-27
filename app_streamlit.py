"""
Smart Librarian - Streamlit UI (optional)
Run with: streamlit run app_streamlit.py
"""
import os
import json
import streamlit as st
from openai import OpenAI

from rag.retriever import search_books
from profanity_filter import is_clean
from tools.summary_tool import get_summary_by_title

st.set_page_config(page_title="Smart Librarian", page_icon="📚")
st.title("📚 Smart Librarian")

MODEL = os.environ.get("GPT_MODEL", "gpt-4o-mini")
SYSTEM_PROMPT = (
    "You are Smart Librarian, a helpful assistant that recommends exactly ONE book "
    "based on the user's interests. Use the retrieved CONTEXT and only choose from the "
    "provided titles. After choosing, call the tool get_summary_by_title to fetch a detailed summary."
)

def tool_schema():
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

if "history" not in st.session_state:
    st.session_state["history"] = []

with st.sidebar:
    st.markdown("### Options")
    enable_tts = st.checkbox("Text-to-Speech (save mp3)", value=False)
    tts_voice = st.selectbox("Voice", ["alloy", "verse", "aria"], index=0)
    gen_image = st.checkbox("Generate a cover image", value=False)
    st.caption("Note: Requires valid OpenAI API key in environment.")

user_q = st.text_input("Tell me what you're in the mood for (e.g., 'friendship and magic', 'war stories')")

if st.button("Ask"):
    if not user_q.strip():
        st.warning("Please enter your interests or a question.")
        st.stop()

    if not is_clean(user_q):
        st.error("Let's keep it respectful. Please rephrase without offensive language.")
        st.stop()

    client = OpenAI()

    hits = search_books(user_q, top_k=3)
    if not hits:
        st.info("I couldn't find anything relevant. Try rephrasing your interests.")
        st.stop()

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

    resp = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=tool_schema(),
        tool_choice="auto",
        temperature=0.2,
    )
    msg = resp.choices[0].message

    # execute tool call (or fallback)
    messages.append(msg)
    if getattr(msg, "tool_calls", None):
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
    else:
        chosen = next((t for t in available_titles if t.lower() in (msg.content or "").lower()), available_titles[0])
        tool_result = get_summary_by_title(title=chosen)
        messages.append({
            "role": "tool",
            "tool_call_id": "manual_1",
            "name": "get_summary_by_title",
            "content": tool_result,
        })

    final = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0.3,
    )
    final_text = final.choices[0].message.content
    st.markdown(final_text)

    # Optional: TTS
    if enable_tts:
        from tts import tts_to_file
        path = tts_to_file(final_text, out_path="smart_librarian_answer.mp3", voice=tts_voice)
        with open(path, "rb") as f:
            st.download_button("Download audio", data=f, file_name="answer.mp3")

    # Optional: Image generation
    if gen_image:
        from image_gen import generate_cover
        prompt = f"Create a tasteful, minimalist book cover that represents: {available_titles[0]}. Style: clean, modern, readable."
        img_path = generate_cover(prompt, out_path="generated_cover.png")
        st.image(img_path, caption="AI-generated cover (illustrative)")

    st.session_state["history"].append({"user": user_q, "assistant": final_text})

st.markdown("---")
for turn in st.session_state["history"]:
    st.chat_message("user").write(turn["user"])
    st.chat_message("assistant").write(turn["assistant"])
