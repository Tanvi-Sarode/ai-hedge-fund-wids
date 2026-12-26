"""One place to pick the LLM, so every week uses the same settings from .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(REPO_ROOT / ".env")


def get_llm(temperature: float = 0):
    """Return a chat model based on LLM_PROVIDER in .env (groq or ollama)."""
    provider = os.getenv("LLM_PROVIDER", "groq").lower().strip()

    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=os.getenv("OLLAMA_MODEL", "llama3.1"), temperature=temperature)

    if provider != "groq":
        raise ValueError(f"LLM_PROVIDER must be 'groq' or 'ollama', got '{provider}'. Check your .env")

    key = os.getenv("GROQ_API_KEY", "")
    if not key or key == "paste_your_key_here":
        raise RuntimeError(
            "GROQ_API_KEY is missing. Copy .env.example to .env (in the repo root) and paste your key. "
            "On Colab, use the Secrets tab and set os.environ['GROQ_API_KEY'] before running."
        )

    from langchain_groq import ChatGroq
    return ChatGroq(
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        temperature=temperature,
        max_retries=3,  # free tier hits rate limits, this waits and retries
    )
