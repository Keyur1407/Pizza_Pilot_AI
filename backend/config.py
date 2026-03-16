from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    groq_api_key: str
    model_name: str = "llama3-70b-8192"
    temperature: float = 0.2
    backend_host: str = "0.0.0.0"
    backend_port: int = 8000


def get_settings() -> Settings:
    groq_api_key = os.getenv("GROQ_API_KEY", "").strip()
    model_name = os.getenv("GROQ_MODEL", "llama3-70b-8192").strip()
    temperature = float(os.getenv("GROQ_TEMPERATURE", "0.2"))
    backend_host = os.getenv("BACKEND_HOST", "0.0.0.0").strip()
    backend_port = int(os.getenv("BACKEND_PORT", "8000"))

    return Settings(
        groq_api_key=groq_api_key,
        model_name=model_name,
        temperature=temperature,
        backend_host=backend_host,
        backend_port=backend_port,
    )


def validate_settings(settings: Settings) -> None:
    if not settings.groq_api_key:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Set it in your environment or .env file before starting the backend."
        )
