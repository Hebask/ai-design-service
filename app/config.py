from pydantic import BaseModel
from dotenv import load_dotenv
import os

load_dotenv()


class Settings(BaseModel):
    # Ollama
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "deepseek-r1")

    # Hugging Face
    hf_token: str = os.getenv("HF_TOKEN", "")
    hf_sdxl_model: str = os.getenv("HF_SDXL_MODEL", "stabilityai/stable-diffusion-xl-base-1.0")
    hf_timeout_sec: int = int(os.getenv("HF_TIMEOUT_SEC", "120"))

    # API behavior
    max_user_chars: int = 2000


settings = Settings()
