"""
Modul Rekomendasi Berdasarkan Kalimat Pengguna / Perasaan (Mode 2).

Alur:
    Input kalimat -> Text Preprocessing (pipeline identik dengan training)
    -> TF-IDF Vectorization (transform menggunakan vectorizer hasil training,
    BUKAN fit ulang) -> Cosine Similarity terhadap seluruh lirik lagu ->
    Ranking similarity -> Top-K lagu.

Mode ini murni menggunakan representasi vektor TF-IDF dan cosine similarity,
bukan pencocokan kata (keyword matching) sederhana.
"""

from __future__ import annotations

from typing import List

from sklearn.metrics.pairwise import cosine_similarity

from preprocessing.text_preprocessing import get_preprocessor
from recommendation.model_loader import RecommenderArtifacts
from utils import config
from utils.logger import setup_logger

logger = setup_logger("recommend_by_text")


class EmptyQueryError(Exception):
    """Dilempar ketika input kalimat pengguna kosong setelah preprocessing."""


# Preprocessor dibuat satu kali dan dipakai ulang (stateless, thread-safe
# untuk operasi baca) agar tidak menginisialisasi Sastrawi berulang kali
# pada setiap request.
_preprocessor = get_preprocessor(use_stemming=True, use_normalization=True)


def recommend_by_text(
    query_text: str,
    artifacts: RecommenderArtifacts,
    top_k: int = config.TOP_K_RECOMMENDATIONS,
) -> dict:
    """Menghasilkan Top-K lagu yang paling sesuai dengan kalimat pengguna.

    Args:
        query_text: Kalimat bebas dari pengguna, mis. "Aku lagi sedih karena
            baru putus."
        artifacts: Artefak model (vectorizer & similarity metadata).
        top_k: Jumlah rekomendasi yang ingin ditampilkan.

    Returns:
        Dictionary berisi query asli, query setelah preprocessing, dan
        daftar rekomendasi lagu beserta skor similarity-nya.

    Raises:
        EmptyQueryError: Jika kalimat pengguna kosong atau hanya berisi
            stopword/karakter yang seluruhnya terbuang saat preprocessing.
    """
    if not query_text or not query_text.strip():
        raise EmptyQueryError("Kalimat tidak boleh kosong.")

    # 1. Text Preprocessing -- pipeline identik dengan proses training.
    clean_query = _preprocessor.preprocess(query_text)

    if not clean_query.strip():
        raise EmptyQueryError(
            "Kalimat yang Anda masukkan tidak menghasilkan kata kunci yang "
            "cukup setelah preprocessing. Coba gunakan kalimat lain."
        )

    # 2. TF-IDF Vectorization menggunakan vectorizer HASIL TRAINING
    #    (hanya transform, tidak fit ulang) agar berada di ruang vektor
    #    yang sama dengan korpus lirik lagu.
    query_vector = artifacts.vectorizer.transform([clean_query])

    # 3. Cosine Similarity antara query dan seluruh lirik lagu.
    lyric_matrix = artifacts.tfidf_matrix
    if lyric_matrix is None:
        # Fallback: rekonstruksi matrix dari vectorizer + corpus metadata
        # jika file tfidf_matrix.pkl tidak tersedia.
        lyric_matrix = artifacts.vectorizer.transform(
            artifacts.songs_metadata["clean_lyric"].astype(str).tolist()
        )

    similarity_scores = cosine_similarity(query_vector, lyric_matrix).flatten()

    # 4. Ranking similarity (descending).
    ranked_indices = similarity_scores.argsort()[::-1]

    metadata = artifacts.songs_metadata
    recommendations: List[dict] = []
    for idx in ranked_indices:
        score = float(similarity_scores[idx])
        if score <= 0.0:
            # Tidak relevan sama sekali, hentikan agar tidak menampilkan
            # lagu acak yang tidak berhubungan dengan kalimat pengguna.
            break
        row = metadata.loc[idx]
        recommendations.append(
            {
                "id": int(idx),
                "title": row[config.COLUMN_TITLE],
                "artist": row[config.COLUMN_ARTIST],
                "emotion": row.get(config.COLUMN_EMOTION, None),
                "similarity_score": round(score, 4),
            }
        )
        if len(recommendations) >= top_k:
            break

    logger.info(
        "Rekomendasi Mode 2 untuk query '%s' -> '%s': %d hasil ditemukan.",
        query_text,
        clean_query,
        len(recommendations),
    )

    return {
        "query": query_text,
        "clean_query": clean_query,
        "recommendations": recommendations,
    }
