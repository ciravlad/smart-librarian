"""
(Optional) Speech-to-Text using OpenAI Whisper.
Transcribes an audio file (wav/mp3/m4a).
"""
from openai import OpenAI

def transcribe(path: str) -> str:
    client = OpenAI()
    with open(path, "rb") as f:
        transcript = client.audio.transcriptions.create(
            model="whisper-1",
            file=f
        )
    return transcript.text
