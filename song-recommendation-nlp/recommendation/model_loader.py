"""
Modul Model Loader.

Bertanggung jawab memuat seluruh artefak model (TF-IDF vectorizer, similarity
matrix, metadata lagu) hasil training dari folder models/. Menggunakan
pola singleton sederhana agar model hanya dimuat sekali ke memori selama
aplikasi Flask berjalan (tidak reload setiap request).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import joblib
import pandas as pd

from utils import config
from utils.logger import setup_logger

logger = setup_logger("model_loader")


@dataclass
class RecommenderArtifacts:
    """Kumpulan artefak model yang dibutuhkan untuk melakukan rekomendasi."""

    vectorizer: object
    tfidf_matrix: object
    similarity_matrix: object
    songs_metadata: pd.DataFrame


class ModelNotTrainedError(RuntimeError):
    """Dilempar ketika file model belum tersedia (training belum dijalankan)."""


_artifacts_cache: Optional[RecommenderArtifacts] = None


def _check_model_files_exist() -> None:
    required_files = [
        config.TFIDF_VECTORIZER_PATH,
        config.SIMILARITY_MATRIX_PATH,
        config.SONGS_METADATA_PATH,
    ]
    missing = [f for f in required_files if not os.path.exists(f)]
    if missing:
        missing_str = "\n  - ".join(missing)
        raise ModelNotTrainedError(
            "Model belum tersedia. Jalankan 'python training/train_model.py' "
            f"terlebih dahulu untuk melakukan training. File yang hilang:\n  - {missing_str}"
        )


def load_artifacts(force_reload: bool = False) -> RecommenderArtifacts:
    """Memuat seluruh artefak model dari disk, dengan in-memory caching.

    Args:
        force_reload: Jika True, memuat ulang dari disk meski sudah ada
            di cache (berguna setelah training ulang di runtime yang sama).

    Returns:
        RecommenderArtifacts berisi vectorizer, similarity matrix, dan
        metadata lagu.

    Raises:
        ModelNotTrainedError: Jika file model belum ada di folder models/.
    """
    global _artifacts_cache

    if _artifacts_cache is not None and not force_reload:
        return _artifacts_cache

    _check_model_files_exist()

    logger.info("Memuat model dari folder '%s'...", config.MODELS_DIR)

    vectorizer = joblib.load(config.TFIDF_VECTORIZER_PATH)
    similarity_matrix = joblib.load(config.SIMILARITY_MATRIX_PATH)
    songs_metadata = joblib.load(config.SONGS_METADATA_PATH)

    tfidf_matrix = None
    if os.path.exists(config.TFIDF_MATRIX_PATH):
        tfidf_matrix = joblib.load(config.TFIDF_MATRIX_PATH)

    logger.info(
        "Model berhasil dimuat: %d lagu, vocabulary size %d.",
        len(songs_metadata),
        len(vectorizer.vocabulary_),
    )

    _artifacts_cache = RecommenderArtifacts(
        vectorizer=vectorizer,
        tfidf_matrix=tfidf_matrix,
        similarity_matrix=similarity_matrix,
        songs_metadata=songs_metadata,
    )
    return _artifacts_cache


def is_model_available() -> bool:
    """Mengecek apakah seluruh file model sudah tersedia di disk."""
    required_files = [
        config.TFIDF_VECTORIZER_PATH,
        config.SIMILARITY_MATRIX_PATH,
        config.SONGS_METADATA_PATH,
    ]
    return all(os.path.exists(f) for f in required_files)
