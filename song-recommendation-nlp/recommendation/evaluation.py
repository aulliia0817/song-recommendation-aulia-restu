"""
Modul Evaluasi Sistem Rekomendasi (Content-Based Filtering).

Karena sistem ini bersifat content-based (bukan collaborative filtering
dengan data interaksi pengguna eksplisit), evaluasi dilakukan dengan
pendekatan yang umum digunakan pada penelitian sistem rekomendasi berbasis
konten: menggunakan label emosi sebagai proxy relevansi.

Asumsi evaluasi:
    Sebuah lagu rekomendasi dianggap "relevan" terhadap lagu query apabila
    keduanya memiliki label emosi yang sama. Asumsi ini beralasan karena
    tujuan sistem adalah merekomendasikan lagu dengan kemiripan tema/nuansa
    perasaan, dan label emosi merepresentasikan ground truth tema tersebut.

Metrik yang dihitung:
    - Precision@K : proporsi lagu relevan di antara K rekomendasi teratas.
    - Recall@K    : proporsi lagu relevan yang berhasil ditemukan dari
                    seluruh lagu relevan yang tersedia di dataset (dibatasi
                    K agar sebanding dengan precision).
"""

from __future__ import annotations

from typing import Dict

import pandas as pd

from recommendation.model_loader import RecommenderArtifacts
from recommendation.recommend_by_title import recommend_by_title
from utils import config
from utils.logger import setup_logger

logger = setup_logger("evaluation")


def evaluate_precision_recall_at_k(
    artifacts: RecommenderArtifacts,
    k: int = config.EVALUATION_K,
) -> Dict[str, float]:
    """Menghitung rata-rata Precision@K dan Recall@K untuk seluruh lagu.

    Untuk setiap lagu dalam dataset, sistem menghasilkan Top-K rekomendasi
    (Mode 1), kemudian dihitung berapa banyak dari K rekomendasi tersebut
    yang memiliki label emosi sama dengan lagu sumber (dianggap relevan).

    Args:
        artifacts: Artefak model hasil training.
        k: Nilai K untuk evaluasi (default sesuai config.EVALUATION_K).

    Returns:
        Dictionary berisi rata-rata precision@k, recall@k, dan jumlah lagu
        yang dievaluasi.
    """
    metadata = artifacts.songs_metadata

    if config.COLUMN_EMOTION not in metadata.columns:
        logger.warning("Kolom emosi tidak tersedia, evaluasi dilewati.")
        return {"precision_at_k": 0.0, "recall_at_k": 0.0, "n_songs_evaluated": 0, "k": k}

    precisions = []
    recalls = []

    emotion_counts = metadata[config.COLUMN_EMOTION].value_counts().to_dict()

    for idx, row in metadata.iterrows():
        title = row[config.COLUMN_TITLE]
        true_emotion = row[config.COLUMN_EMOTION]

        try:
            result = recommend_by_title(title, artifacts, top_k=k)
        except Exception:  # noqa: BLE001
            continue

        recommended = result["recommendations"]
        if not recommended:
            continue

        relevant_hits = sum(1 for rec in recommended if rec.get("emotion") == true_emotion)

        precision = relevant_hits / len(recommended)
        # Total lagu relevan di dataset (di luar lagu itu sendiri).
        total_relevant = max(emotion_counts.get(true_emotion, 1) - 1, 1)
        recall = relevant_hits / min(total_relevant, k)

        precisions.append(precision)
        recalls.append(recall)

    avg_precision = round(sum(precisions) / len(precisions), 4) if precisions else 0.0
    avg_recall = round(sum(recalls) / len(recalls), 4) if recalls else 0.0

    logger.info(
        "Evaluasi selesai: Precision@%d=%.4f, Recall@%d=%.4f (n=%d lagu)",
        k, avg_precision, k, avg_recall, len(precisions),
    )

    return {
        "precision_at_k": avg_precision,
        "recall_at_k": avg_recall,
        "n_songs_evaluated": len(precisions),
        "k": k,
    }


if __name__ == "__main__":
    from recommendation.model_loader import load_artifacts

    artifacts = load_artifacts()
    metrics = evaluate_precision_recall_at_k(artifacts)
    print("Hasil Evaluasi Sistem Rekomendasi (proxy: kesamaan label emosi)")
    print(f"  Precision@{metrics['k']}: {metrics['precision_at_k']}")
    print(f"  Recall@{metrics['k']}   : {metrics['recall_at_k']}")
    print(f"  Jumlah lagu dievaluasi: {metrics['n_songs_evaluated']}")
