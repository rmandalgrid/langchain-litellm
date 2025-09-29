"""Configuration settings for the LLM application."""

from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Application settings."""
    
    # LLM Configuration
    model_name: str = "Llama-3.2-1B-Instruct-Q4_0.gguf"
    model_path: Optional[str] = None
    temperature: float = 0.7
    max_tokens: int = 512
    streaming: bool = True
    
    # API Configuration
    host: str = "127.0.0.1"
    port: int = 8000
    debug: bool = False
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
