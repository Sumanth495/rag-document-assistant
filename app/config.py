"""Centralized configuration, loaded from environment variables / .env."""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # OpenRouter is OpenAI-API-compatible, so the LLM is called via an
    # OpenAI-style client pointed at OpenRouter's base URL. Any model slug
    # OpenRouter serves works here, e.g. "anthropic/claude-3.5-sonnet",
    # "meta-llama/llama-3.1-8b-instruct:free", "google/gemini-flash-1.5".
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    llm_model: str = "meta-llama/llama-3.1-8b-instruct"

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-base"

    vector_store_dir: str = "./data/vector_store"
    collection_name: str = "documents"

    # Chunking
    chunk_target_tokens: int = 300
    chunk_overlap_sentences: int = 1
    semantic_similarity_threshold: float = 0.55

    # Retrieval
    dense_top_k: int = 20
    sparse_top_k: int = 20
    rrf_k: int = 60          # standard RRF damping constant
    rerank_top_k: int = 5    # how many chunks survive re-ranking to reach the LLM


settings = Settings()
