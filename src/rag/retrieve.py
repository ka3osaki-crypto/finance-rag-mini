from pathlib import Path
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from .config import settings

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# クエリ拡張（契約/NDAで守秘を聞かれたら広げる）
EXPANSIONS = {
    "守秘義務": ["秘密保持", "秘密情報", "開示", "漏えい", "第三者", "目的外", "NDA"],
    "秘密保持": ["守秘", "秘密情報", "開示", "漏えい", "第三者"],
}

IMPORTANT_TERMS = ["秘密保持", "秘密情報", "守秘", "開示", "漏えい", "第三者", "目的外", "返還", "消去"]

def _load_index():
    chunks_path = Path(settings.chunks_csv)
    emb_path = Path(settings.embeddings_npy)
    if not chunks_path.exists():
        raise FileNotFoundError(f"Missing: {settings.chunks_csv} (run ingest)")
    if not emb_path.exists():
        raise FileNotFoundError(f"Missing: {settings.embeddings_npy} (run build-index)")
    df = pd.read_csv(chunks_path)
    emb = np.load(emb_path)
    if len(df) != emb.shape[0]:
        raise ValueError(f"Row mismatch: chunks={len(df)} vs embeddings={emb.shape[0]}")
    return df, emb

def _expand_query(query: str) -> str:
    q = query
    for k, adds in EXPANSIONS.items():
        if k in query:
            q = q + " " + " ".join(adds)
            break
    return q

def _keyword_boost(query: str, text: str) -> float:
    # 強めに効かせる（topKに押し上げる）
    score = 0.0
    for term in IMPORTANT_TERMS:
        if term in query and term in text:
            score += 0.15
        elif term in text:
            score += 0.05
    return score

def retrieve(query: str, top_k: int | None = None, threshold: float | None = None, model_name: str = DEFAULT_MODEL):
    top_k = top_k if top_k is not None else settings.top_k
    threshold = threshold if threshold is not None else settings.threshold

    df, emb = _load_index()

    model = SentenceTransformer(model_name)

    q2 = _expand_query(query)
    qvec = model.encode([q2], normalize_embeddings=True)
    qvec = np.asarray(qvec, dtype=np.float32)[0]

    base = emb @ qvec
    hybrid = base.copy()

    texts = df["chunk_text"].fillna("").astype(str).tolist()
    for i, txt in enumerate(texts):
        hybrid[i] = float(base[i]) + _keyword_boost(query, txt)

    idx = np.argsort(-hybrid)[: max(top_k, 1)]
    results = []
    for i in idx:
        s = float(hybrid[i])
        if s < threshold:
            continue
        row = df.iloc[int(i)].to_dict()
        row["score"] = s
        row["score_base"] = float(base[i])
        row["query_used"] = q2
        results.append(row)
    return results
