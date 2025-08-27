"""
(Optional) Text-to-Speech using OpenAI (tts-1).
Saves an audio file from provided text.
"""
import os
from openai import OpenAI

def tts_to_file(text: str, out_path: str = "output.mp3", voice: str = "alloy") -> str:
    client = OpenAI()
    resp = client.audio.speech.create(
        model="tts-1",
        voice=voice,
        input=text
    )
    with open(out_path, "wb") as f:
        f.write(resp.content)
    return out_path
