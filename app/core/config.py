from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # API Keys (loaded automatically from .env)
    GEMINI_API_KEY: str

    # Qdrant Configuration (uses local disk if QDRANT_URL is not set)
    QDRANT_PATH: str = "./qdrant_db"
    QDRANT_URL: str | None = None
    QDRANT_API_KEY: str | None = None

    # Collection & Model Configuration
    COLLECTION_NAME: str = "company_docs"
    DENSE_MODEL: str = "BAAI/bge-small-en-v1.5"
    SPARSE_MODEL: str = "Qdrant/bm25"
    RERANKER_MODEL: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    LLM_MODEL: str = "gemini-3.5-flash-lite"

    # Chunking Configuration
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()