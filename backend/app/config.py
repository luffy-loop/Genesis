import os
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = BACKEND_DIR.parent


def _default_index_dir() -> Path:
    if os.getenv("VERCEL") or os.getenv("VERCEL_ENV"):
        return Path("/tmp") / "academia-ai-index"
    return BACKEND_DIR / "data" / "index"


class Settings(BaseSettings):
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    gemini_embedding_model: str = "gemini-embedding-001"
    regulations_pdf: Path = BACKEND_DIR / "data" / "KLH_Document.pdf"
    index_dir: Path = Field(default_factory=_default_index_dir)
    frontend_origin: str = "http://localhost:5173"

    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
