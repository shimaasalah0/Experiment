"""Sends one prompt to a local Ollama model and returns the answer with its settings."""
import time

import ollama

from src.config import CONTEXT_LENGTH


def ask(model, prompt, temperature, seed, think=None):
    """think=False switches off the reasoning step of "thinking" models such as qwen3 (much faster)."""
    extra = {} if think is None else {"think": think}
    start = time.perf_counter()
    response = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": temperature, "seed": seed, "num_ctx": CONTEXT_LENGTH},
        **extra,
    )
    seconds = time.perf_counter() - start
    return {
        "model": model,
        "temperature": temperature,
        "seed": seed,
        "think": think,
        "text": response.message.content,
        "seconds": round(seconds, 2),
    }


def installed_models():
    return {m.model: m.digest for m in ollama.list().models}
