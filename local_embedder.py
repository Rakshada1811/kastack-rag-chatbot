"""
local_embedder.py
Fallback TF-IDF based embedder when sentence-transformers can't download models.
Keeps sparse matrices to avoid memory issues on large datasets.
"""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from typing import List
import scipy.sparse as sp


class LocalTFIDFEmbedder:
    """TF-IDF based embedder — no internet needed, fully local. Uses sparse matrices."""

    def __init__(self, max_features=1024):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            sublinear_tf=True,
            strip_accents='unicode',
            analyzer='word',
            stop_words='english'
        )
        self.fitted = False

    def fit(self, texts: List[str]):
        self.vectorizer.fit(texts)
        self.fitted = True

    def encode(self, texts: List[str], batch_size=256, show_progress_bar=False,
               convert_to_numpy=True, normalize_embeddings=True) -> np.ndarray:
        if not self.fitted:
            self.fit(texts)

        # Process in batches to avoid memory issues
        results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            embs = self.vectorizer.transform(batch)  # sparse
            if normalize_embeddings:
                embs = normalize(embs)
            results.append(embs.toarray().astype(np.float32))  # dense per batch

            if show_progress_bar and i % 10000 == 0:
                print(f"  Encoding: {i}/{len(texts)}")

        return np.vstack(results)


def get_embedder(use_local=False):
    """Returns sentence-transformer model if available, else local TF-IDF."""
    if use_local:
        print("[Embedder] Using local TF-IDF embedder (offline mode)")
        return LocalTFIDFEmbedder(max_features=1024)
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        print("[Embedder] Using sentence-transformers (all-MiniLM-L6-v2)")
        return model
    except Exception as e:
        print(f"[Embedder] sentence-transformers unavailable, falling back to TF-IDF")
        return LocalTFIDFEmbedder(max_features=1024)
