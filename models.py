"""The chat models used by the agents. Change them in .env, not here."""

import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

MODEL = os.environ.get("MODEL", "google_genai:gemini-3.1-flash-lite")
STRONG_MODEL = os.environ.get("STRONG_MODEL", MODEL)


def get_models():
    """Return (model, strong_model). The strong model runs the coordinating agent."""
    return init_chat_model(MODEL), init_chat_model(STRONG_MODEL)
