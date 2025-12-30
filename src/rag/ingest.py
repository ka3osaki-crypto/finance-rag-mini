import pandas as pd
from .config import settings

def ingest() -> None:
    df = pd.read_csv(settings.raw_documents_csv)

    required = {"doc_id", "doc_type", "title", "article_id", "text"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in documents.csv: {sorted(missing)}")

    out = df.copy()
    out["chunk_id"] = out["doc_id"].astype(str) + "::" + out["article_id"].astype(str)
    out = out.rename(columns={"text": "chunk_text"})[
        ["chunk_id", "doc_id", "doc_type", "title", "article_id", "chunk_text"]
    ]

    out.to_csv(settings.chunks_csv, index=False)
    print(f"Wrote: {settings.chunks_csv} ({len(out)} chunks)")
