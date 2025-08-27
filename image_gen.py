"""
(Optional) Generate a representative image (e.g., a stylized cover) for a recommended book.
"""
import os
from openai import OpenAI

def generate_cover(prompt: str, out_path: str = "cover.png", size: str = "1024x1024") -> str:
    client = OpenAI()
    r = client.images.generate(
        model="gpt-image-1",
        prompt=prompt,
        size=size
    )
    import base64
    image_b64 = r.data[0].b64_json
    with open(out_path, "wb") as f:
        f.write(base64.b64decode(image_b64))
    return out_path
