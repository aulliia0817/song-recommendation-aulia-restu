"""
Script Visualisasi Dataset & Model.

Menghasilkan gambar visualisasi berikut ke folder static/visualizations/:
    1. word_cloud.png            -> Word Cloud dari seluruh lirik lagu
    2. distribusi_emosi.png      -> Distribusi label emosi
    3. distribusi_panjang_lirik.png -> Distribusi panjang lirik (jumlah kata)
    4. frekuensi_kata.png        -> Frekuensi kata terbanyak (setelah preprocessing)
    5. tfidf_vocabulary.png      -> Top kata dengan skor TF-IDF rata-rata tertinggi
    6. heatmap_cosine_similarity.png -> Heatmap cosine similarity antar lagu (sampel)

Prasyarat: model harus sudah dilatih (python training/train_model.py).

Jalankan dengan:
    python notebooks/visualize.py
"""

from __future__ import annotations

import os
import sys
from collections import Counter

import matplotlib

matplotlib.use("Agg")  # Backend non-interaktif agar bisa berjalan tanpa display (headless/server).

import matplotlib.pyplot as plt
import numpy as np
from wordcloud import WordCloud

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from recommendation.model_loader import ModelNotTrainedError, load_artifacts  # noqa: E402
from utils import config  # noqa: E402
from utils.logger import setup_logger  # noqa: E402

logger = setup_logger("visualize")

# Palet warna selaras dengan tema web (amber di atas latar gelap).
COLOR_BG = "#100f16"
COLOR_ACCENT = "#e8a53f"
COLOR_TEXT = "#f3ede1"
EMOTION_COLORS = {
    "bahagia": "#e8a53f",
    "sedih": "#6f90d8",
    "marah": "#d1665c",
    "takut": "#9b7ad9",
}


def _apply_dark_style(fig, ax):
    fig.patch.set_facecolor(COLOR_BG)
    ax.set_facecolor(COLOR_BG)
    ax.tick_params(colors=COLOR_TEXT)
    ax.xaxis.label.set_color(COLOR_TEXT)
    ax.yaxis.label.set_color(COLOR_TEXT)
    ax.title.set_color(COLOR_TEXT)
    for spine in ax.spines.values():
        spine.set_color("#3a3847")


def plot_word_cloud(df, out_dir):
    text = " ".join(df["clean_lyric"].astype(str).tolist())
    wc = WordCloud(
        width=1000,
        height=600,
        background_color=COLOR_BG,
        colormap="autumn",
        max_words=150,
    ).generate(text)

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor(COLOR_BG)
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title("Word Cloud Lirik Lagu Indonesia", color=COLOR_TEXT, fontsize=14, pad=14)
    fig.tight_layout()
    path = os.path.join(out_dir, "word_cloud.png")
    fig.savefig(path, dpi=150, facecolor=COLOR_BG)
    plt.close(fig)
    logger.info("Tersimpan: %s", path)


def plot_emotion_distribution(df, out_dir):
    if config.COLUMN_EMOTION not in df.columns:
        return
    counts = df[config.COLUMN_EMOTION].value_counts()
    colors = [EMOTION_COLORS.get(str(l).lower(), COLOR_ACCENT) for l in counts.index]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(counts.index, counts.values, color=colors)
    ax.set_title("Distribusi Label Emosi")
    ax.set_xlabel("Emosi")
    ax.set_ylabel("Jumlah Lagu")
    _apply_dark_style(fig, ax)
    fig.tight_layout()
    path = os.path.join(out_dir, "distribusi_emosi.png")
    fig.savefig(path, dpi=150, facecolor=COLOR_BG)
    plt.close(fig)
    logger.info("Tersimpan: %s", path)


def plot_lyric_length_distribution(df, out_dir):
    lengths = df[config.COLUMN_LYRIC].astype(str).str.split().str.len()

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(lengths, bins=25, color=COLOR_ACCENT, edgecolor=COLOR_BG)
    ax.set_title("Distribusi Panjang Lirik (Jumlah Kata)")
    ax.set_xlabel("Jumlah Kata")
    ax.set_ylabel("Jumlah Lagu")
    _apply_dark_style(fig, ax)
    fig.tight_layout()
    path = os.path.join(out_dir, "distribusi_panjang_lirik.png")
    fig.savefig(path, dpi=150, facecolor=COLOR_BG)
    plt.close(fig)
    logger.info("Tersimpan: %s", path)


def plot_word_frequency(df, out_dir, top_n=20):
    all_tokens = " ".join(df["clean_lyric"].astype(str).tolist()).split()
    counter = Counter(all_tokens)
    most_common = counter.most_common(top_n)
    words = [w for w, _ in most_common][::-1]
    freqs = [f for _, f in most_common][::-1]

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.barh(words, freqs, color=COLOR_ACCENT)
    ax.set_title(f"Top {top_n} Kata Paling Sering Muncul (Setelah Preprocessing)")
    ax.set_xlabel("Frekuensi")
    _apply_dark_style(fig, ax)
    fig.tight_layout()
    path = os.path.join(out_dir, "frekuensi_kata.png")
    fig.savefig(path, dpi=150, facecolor=COLOR_BG)
    plt.close(fig)
    logger.info("Tersimpan: %s", path)


def plot_tfidf_vocabulary(vectorizer, tfidf_matrix, out_dir, top_n=20):
    scores = np.asarray(tfidf_matrix.mean(axis=0)).flatten()
    feature_names = np.array(vectorizer.get_feature_names_out())
    top_indices = scores.argsort()[::-1][:top_n]

    words = feature_names[top_indices][::-1]
    values = scores[top_indices][::-1]

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.barh(words, values, color=COLOR_ACCENT)
    ax.set_title(f"Top {top_n} Vocabulary Berdasarkan Rata-rata Skor TF-IDF")
    ax.set_xlabel("Rata-rata Skor TF-IDF")
    _apply_dark_style(fig, ax)
    fig.tight_layout()
    path = os.path.join(out_dir, "tfidf_vocabulary.png")
    fig.savefig(path, dpi=150, facecolor=COLOR_BG)
    plt.close(fig)
    logger.info("Tersimpan: %s", path)


def plot_similarity_heatmap(similarity_matrix, df, out_dir, sample_n=30):
    n = min(sample_n, similarity_matrix.shape[0])
    sample_idx = np.arange(n)
    sub_matrix = similarity_matrix[np.ix_(sample_idx, sample_idx)]
    labels = df[config.COLUMN_TITLE].iloc[sample_idx].tolist()

    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(sub_matrix, cmap="magma")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=6)
    ax.set_yticklabels(labels, fontsize=6)
    ax.set_title(f"Heatmap Cosine Similarity (Sampel {n} Lagu Pertama)")
    _apply_dark_style(fig, ax)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color=COLOR_TEXT)
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color=COLOR_TEXT)
    fig.tight_layout()
    path = os.path.join(out_dir, "heatmap_cosine_similarity.png")
    fig.savefig(path, dpi=150, facecolor=COLOR_BG)
    plt.close(fig)
    logger.info("Tersimpan: %s", path)


def run_visualizations() -> None:
    try:
        artifacts = load_artifacts()
    except ModelNotTrainedError as exc:
        logger.error(str(exc))
        sys.exit(1)

    out_dir = config.VISUALIZATION_DIR
    os.makedirs(out_dir, exist_ok=True)

    df = artifacts.songs_metadata

    logger.info("Membuat visualisasi dataset & model...")
    plot_word_cloud(df, out_dir)
    plot_emotion_distribution(df, out_dir)
    plot_lyric_length_distribution(df, out_dir)
    plot_word_frequency(df, out_dir)
    plot_tfidf_vocabulary(artifacts.vectorizer, artifacts.tfidf_matrix, out_dir)
    plot_similarity_heatmap(artifacts.similarity_matrix, df, out_dir)
    logger.info("Seluruh visualisasi selesai dibuat di folder: %s", out_dir)


if __name__ == "__main__":
    run_visualizations()
