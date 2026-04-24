
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    GEMINI_API_KEY: str
    MAX_IMAGE_SIZE_MB: float = 10.0
    CONFIDENCE_THRESHOLD: str = "LOW"  # if LLM returns this, fallback to rules
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

settings = Settings()
