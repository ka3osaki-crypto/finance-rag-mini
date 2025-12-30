from dataclasses import dataclass

@dataclass(frozen=True)
class Settings:
    # Paths
    raw_documents_csv: str = "data/raw/documents.csv"
    chunks_csv: str = "data/processed/chunks.csv"
    embeddings_npy: str = "data/processed/embeddings.npy"

    # Retrieval (later)
    top_k: int = 3
    threshold: float = 0.78

settings = Settings()
