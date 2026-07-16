"""Konfigurasi terpusat: path file dan hyperparameter model.

Menyimpan seluruh konstanta path & parameter pada satu tempat agar mudah
diubah tanpa perlu menelusuri seluruh source code.
"""

from __future__ import annotations

import os

# ---------------------------------------------------------------------------
# Path dasar project
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_PATH = os.path.join(BASE_DIR, "dataset", "indo-song-emot.csv")

MODELS_DIR = os.path.join(BASE_DIR, "models")
TFIDF_VECTORIZER_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")
SIMILARITY_MATRIX_PATH = os.path.join(MODELS_DIR, "similarity_matrix.pkl")
SONGS_METADATA_PATH = os.path.join(MODELS_DIR, "songs_metadata.pkl")
TFIDF_MATRIX_PATH = os.path.join(MODELS_DIR, "tfidf_matrix.pkl")

STATIC_DIR = os.path.join(BASE_DIR, "static")
VISUALIZATION_DIR = os.path.join(STATIC_DIR, "visualizations")

# ---------------------------------------------------------------------------
# Kolom dataset
# ---------------------------------------------------------------------------
COLUMN_TITLE = "title"
COLUMN_ARTIST = "artist"
COLUMN_LYRIC = "full"
COLUMN_REFF = "reff"
COLUMN_EMOTION = "emotion"

# ---------------------------------------------------------------------------
# Parameter TF-IDF
#
# max_features=3000  -> Membatasi ukuran vocabulary agar model tetap ringkas
#                        dan menghindari kata-kata yang sangat jarang muncul
#                        (long-tail) yang justru menambah noise, mengingat
#                        ukuran dataset relatif kecil (~300+ lagu).
# ngram_range=(1, 2)  -> Menangkap unigram dan bigram sehingga frasa pendek
#                        yang bermakna (mis. "jatuh cinta", "putus cinta")
#                        tetap dapat direpresentasikan, tidak hanya kata
#                        tunggal.
# min_df=2            -> Kata harus muncul di minimal 2 dokumen (lagu) agar
#                        dianggap relevan; menyaring typo/kata unik yang
#                        hanya muncul sekali dan tidak berguna untuk mengukur
#                        kemiripan antar lagu.
# max_df=0.85         -> Kata yang muncul di lebih dari 85% dokumen dibuang
#                        karena terlalu umum (mirip stopword tambahan) dan
#                        tidak diskriminatif untuk membedakan lagu.
# sublinear_tf=True   -> Menggunakan skala logaritmik pada term frequency
#                        (1 + log(tf)) agar kata yang berulang sangat sering
#                        (umum pada reff lagu) tidak mendominasi secara
#                        berlebihan terhadap skor similarity.
# ---------------------------------------------------------------------------
TFIDF_PARAMS = {
    "max_features": 3000,
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_df": 0.85,
    "sublinear_tf": True,
}

# Jumlah rekomendasi default yang ditampilkan
TOP_K_RECOMMENDATIONS = 5

# Jumlah K untuk evaluasi Precision@K / Recall@K
EVALUATION_K = 5

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(VISUALIZATION_DIR, exist_ok=True)
