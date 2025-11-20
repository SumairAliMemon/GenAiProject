"""Core configuration for GenAi Project."""
import os
from typing import Optional
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Environment variables with defaults
DEBUG = os.getenv("DEBUG", "false").lower() == "true"
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
PROJECT_NAME = "GenAi Project"
PROJECT_VERSION = "0.1.0"

# API settings
API_HOST = os.getenv("API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("API_PORT", "8000"))

# Gemini API settings
GEMINI_API_KEY: Optional[str] = os.getenv("GEMINI_API_KEY", None)
# Latest Flash model as of November 2025: gemini-2.5-flash (or gemini-1.5-flash as fallback)
GEMINI_MODEL_NAME: str = os.getenv("GEMINI_MODEL_NAME", "gemini-2.5-flash")

# Optional: LLM and embedding model settings
LLM_MODEL_NAME: Optional[str] = os.getenv("LLM_MODEL_NAME", None)
EMBEDDINGS_MODEL_NAME: Optional[str] = os.getenv("EMBEDDINGS_MODEL_NAME", "all-MiniLM-L6-v2")

# Optional: vector store settings
CHROMA_PERSIST_DIR: Optional[str] = os.getenv("CHROMA_PERSIST_DIR", None)


def get_settings():
    """Return current settings as a dictionary."""
    return {
        "debug": DEBUG,
        "log_level": LOG_LEVEL,
        "project_name": PROJECT_NAME,
        "project_version": PROJECT_VERSION,
        "api_host": API_HOST,
        "api_port": API_PORT,
        "llm_model_name": LLM_MODEL_NAME,
        "embeddings_model_name": EMBEDDINGS_MODEL_NAME,
        "chroma_persist_dir": CHROMA_PERSIST_DIR,
    }
