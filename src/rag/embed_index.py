from pathlib import Path
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from .config import settings

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

def build_index(model_name: str = DEFAULT_MODEL) -> None:
    """
    Read chunks.csv, embed chunk_text, save embeddings.npy
    """
    chunks_path = Path(settings.chunks_csv)
    if not chunks_path.exists():
        raise FileNotFoundError(f"Missing chunks file: {settings.chunks_csv}. Run ingest first.")

    df = pd.read_csv(settings.chunks_csv)
    if "chunk_text" not in df.columns:
        raise ValueError("chunks.csv must have 'chunk_text' column")

    texts = df["chunk_text"].fillna("").astype(str).tolist()

    model = SentenceTransformer(model_name)
    emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)

    emb = np.asarray(emb, dtype=np.float32)
    Path(settings.embeddings_npy).parent.mkdir(parents=True, exist_ok=True)
    np.save(settings.embeddings_npy, emb)

    print(f"Wrote: {settings.embeddings_npy} shape={emb.shape}")
