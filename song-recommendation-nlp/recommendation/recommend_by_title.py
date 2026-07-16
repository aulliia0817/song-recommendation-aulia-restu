"""
Modul Rekomendasi Berdasarkan Judul Lagu (Mode 1).

Alur:
    Cari lagu -> Ambil vektor TF-IDF lagu -> Cosine Similarity (sudah
    dihitung saat training) -> Urutkan similarity -> Top-K lagu paling mirip
    (lagu itu sendiri dikecualikan dari hasil).
"""

from __future__ import annotations

from difflib import get_close_matches
from typing import List, Optional

import pandas as pd

from recommendation.model_loader import RecommenderArtifacts
from utils import config
from utils.logger import setup_logger

logger = setup_logger("recommend_by_title")


class SongNotFoundError(Exception):
    """Dilempar ketika judul lagu tidak ditemukan pada dataset."""

    def __init__(self, title: str, suggestions: Optional[List[str]] = None):
        self.title = title
        self.suggestions = suggestions or []
        message = f"Lagu dengan judul '{title}' tidak ditemukan."
        if self.suggestions:
            message += f" Mungkin maksud Anda: {', '.join(self.suggestions)}?"
        super().__init__(message)


def _find_song_index(title: str, metadata: pd.DataFrame) -> int:
    """Mencari index lagu berdasarkan judul (case-insensitive, exact match).

    Jika tidak ditemukan exact match, mencoba mencari kandidat judul yang
    mirip menggunakan fuzzy matching untuk memberikan saran pada pengguna.
    """
    titles_lower = metadata[config.COLUMN_TITLE].astype(str).str.lower().str.strip()
    query = title.lower().strip()

    exact_matches = metadata.index[titles_lower == query].tolist()
    if exact_matches:
        return exact_matches[0]

    # Coba partial/substring match sebelum menyerah ke fuzzy suggestion.
    contains_matches = metadata.index[titles_lower.str.contains(query, na=False, regex=False)].tolist()
    if contains_matches:
        return contains_matches[0]

    close = get_close_matches(query, titles_lower.tolist(), n=5, cutoff=0.5)
    suggestions = metadata.loc[titles_lower.isin(close), config.COLUMN_TITLE].tolist()
    raise SongNotFoundError(title, suggestions=suggestions)


def get_song_list(metadata: pd.DataFrame) -> List[dict]:
    """Mengembalikan daftar ringkas seluruh lagu (untuk dropdown/autocomplete di UI)."""
    records = metadata[[config.COLUMN_TITLE, config.COLUMN_ARTIST]].reset_index()
    records = records.rename(columns={"index": "id"})
    return records.to_dict(orient="records")


def recommend_by_title(
    title: str,
    artifacts: RecommenderArtifacts,
    top_k: int = config.TOP_K_RECOMMENDATIONS,
) -> dict:
    """Menghasilkan Top-K lagu paling mirip berdasarkan judul lagu input.

    Args:
        title: Judul lagu yang dicari pengguna.
        artifacts: Artefak model (similarity matrix & metadata) hasil training.
        top_k: Jumlah rekomendasi yang ingin ditampilkan.

    Returns:
        Dictionary berisi lagu sumber dan daftar rekomendasi beserta skor
        similarity-nya.

    Raises:
        SongNotFoundError: Jika judul lagu tidak ditemukan pada dataset.
    """
    metadata = artifacts.songs_metadata
    similarity_matrix = artifacts.similarity_matrix

    song_idx = _find_song_index(title, metadata)
    source_song = metadata.loc[song_idx]

    similarity_scores = list(enumerate(similarity_matrix[song_idx]))
    # Urutkan berdasarkan skor similarity secara menurun.
    similarity_scores.sort(key=lambda x: x[1], reverse=True)

    recommendations = []
    for idx, score in similarity_scores:
        if idx == song_idx:
            continue  # Jangan tampilkan lagu yang sama sebagai rekomendasi.
        row = metadata.loc[idx]
        recommendations.append(
            {
                "id": int(idx),
                "title": row[config.COLUMN_TITLE],
                "artist": row[config.COLUMN_ARTIST],
                "emotion": row.get(config.COLUMN_EMOTION, None),
                "similarity_score": round(float(score), 4),
            }
        )
        if len(recommendations) >= top_k:
            break

    logger.info(
        "Rekomendasi Mode 1 untuk '%s' (id=%d): %d hasil ditemukan.",
        title,
        song_idx,
        len(recommendations),
    )

    return {
        "source_song": {
            "id": int(song_idx),
            "title": source_song[config.COLUMN_TITLE],
            "artist": source_song[config.COLUMN_ARTIST],
            "emotion": source_song.get(config.COLUMN_EMOTION, None),
        },
        "recommendations": recommendations,
    }
