"""
Very small, opt-in profanity filter.
If a message contains banned words, we avoid sending to the LLM and reply politely.
"""
import re

BANNED = {
    "badword1", "badword2", "idiot", "moron"  # extend as needed
}

def is_clean(text: str) -> bool:
    tokens = re.findall(r"[\w']+", text.lower())
    return not any(t in BANNED for t in tokens)
