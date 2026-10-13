from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings,SettingsConfigDict
BASE_DIR = Path(__file__).resolve().parents[2]
class Settings(BaseSettings):
    app_name: str = "Agentic IT Support Bot"
    app_env: str = "development"
    GROQ_API_KEY:str=""
    GROQ_MODEL:str=""
    DB_URL:str =""
    TAVILY_API_KEY:str=""
    PINECONE_DB_KEY:str=""
    PINECONE_INDEX_NAME:str=""
    PINECONE_NAMESPACE:str=""
    JINA_API_KEY:str=""
    jina_api_key: str = ""
    EMBEDDING_MODEL: str = "jina-embeddings-v2-base-en"
    TOP_K: int = 4
    MAX_RETRIES: int = 1
    max_retries: int = 1
    ADMIN_API_KEY: str = "change-me"
    AUDIT_DB_PATH: str = str(BASE_DIR / "data" / "audit.db")
    UPLOAD_DIR: str = str(BASE_DIR / "uploads")
    SAMPLE_KB_DIR: str = str(BASE_DIR / "data" / "sample_kb")
    BACKEND_URL: str = "http://127.0.0.1:8000"
    
    model_config = SettingsConfigDict(env_file=str(BASE_DIR / ".env"), extra="ignore")

@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()