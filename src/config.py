from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: str = "local"
    enable_dev_auth: bool = False
    database_url: str
    admin_database_url: str | None = None
    redis_url: str = "redis://localhost:6379/0"
    otel_exporter_otlp_endpoint: str = "http://localhost:6006/v1/traces"
    otel_service_name: str = "enterprise-rag-gateway"

    # Host Ollama / Apple Silicon Metal settings
    ollama_base_url: str = "http://host.docker.internal:11434"
    embedding_model: str = "nomic-embed-text"
    embedding_dim: int = 768
    rerank_model: str = "qllama/bge-reranker-v2-m3:q8_0"
    reranker_provider: str = "ollama"
    mps_reranker_url: str = "http://host.docker.internal:8001/rerank"
    ollama_keep_alive: str = "15m"

    max_cost_per_request: float = 0.15
    cache_threshold: float = 0.93
    rerank_timeout_ms: int = 300
    default_model: str = "gemini-2.5-flash"
    jwt_secret_key: str = "dev-only-change-in-production-secret-key"
    jwt_ttl_minutes: int = 60


settings = Settings()