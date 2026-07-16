"""
Aplikasi Flask - Sistem Rekomendasi Lagu Indonesia Berdasarkan Kemiripan
Lirik Menggunakan Natural Language Processing (TF-IDF dan Cosine Similarity).

Menjalankan aplikasi:
    python app.py

Prasyarat: model harus sudah dilatih terlebih dahulu dengan menjalankan
    python training/train_model.py

Endpoint yang tersedia:
    GET  /                  -> Halaman utama (Home)
    GET  /song/<id>         -> Halaman detail lagu
    GET  /recommend/song    -> Info penggunaan endpoint (dokumentasi ringkas)
    POST /recommend/song    -> Rekomendasi berdasarkan judul lagu (Mode 1)
    GET  /recommend/text    -> Info penggunaan endpoint (dokumentasi ringkas)
    POST /recommend/text    -> Rekomendasi berdasarkan kalimat pengguna (Mode 2)
    GET  /songs             -> Daftar seluruh lagu (untuk dropdown/autocomplete)
    GET  /api/dataset-stats -> Statistik dataset untuk ditampilkan di Home
"""

from __future__ import annotations

import os

from flask import Flask, jsonify, render_template, request

from recommendation.model_loader import ModelNotTrainedError, is_model_available, load_artifacts
from recommendation.recommend_by_text import EmptyQueryError, recommend_by_text
from recommendation.recommend_by_title import SongNotFoundError, get_song_list, recommend_by_title
from utils import config
from utils.data_analysis import analyze_dataset
from utils.logger import setup_logger

logger = setup_logger("app")

app = Flask(__name__)
app.config["JSON_AS_ASCII"] = False  # Agar karakter Bahasa Indonesia tampil normal di JSON


def _get_artifacts_or_none():
    """Helper untuk memuat artefak model, mengembalikan None jika belum ada."""
    try:
        return load_artifacts()
    except ModelNotTrainedError as exc:
        logger.warning(str(exc))
        return None


# ---------------------------------------------------------------------------
# Halaman (Views)
# ---------------------------------------------------------------------------
@app.route("/", methods=["GET"])
def home():
    """Halaman utama: judul penelitian, deskripsi sistem, statistik dataset,
    dan form untuk kedua mode rekomendasi."""
    model_ready = is_model_available()
    dataset_summary = None
    song_list = []

    if model_ready:
        artifacts = _get_artifacts_or_none()
        if artifacts is not None:
            dataset_summary = analyze_dataset(artifacts.songs_metadata, lyric_column=config.COLUMN_LYRIC)
            song_list = get_song_list(artifacts.songs_metadata)

    visualization_images = []
    if os.path.isdir(config.VISUALIZATION_DIR):
        visualization_images = sorted(
            f for f in os.listdir(config.VISUALIZATION_DIR) if f.lower().endswith((".png", ".jpg", ".jpeg"))
        )

    return render_template(
        "index.html",
        model_ready=model_ready,
        dataset_summary=dataset_summary,
        song_list=song_list,
        visualization_images=visualization_images,
    )


@app.route("/song/<int:song_id>", methods=["GET"])
def song_detail(song_id: int):
    """Endpoint GET /song/<id>.

    Menampilkan halaman detail lagu (judul, penyanyi, emosi, lirik lengkap,
    nilai similarity, dan lagu-lagu yang mirip). Jika diakses dengan query
    string `?format=json`, endpoint ini mengembalikan representasi JSON dari
    data yang sama (berguna untuk konsumsi API/AJAX).
    """
    artifacts = _get_artifacts_or_none()
    wants_json = request.args.get("format") == "json"

    if artifacts is None:
        if wants_json:
            return jsonify({"error": "Model belum tersedia. Jalankan training/train_model.py terlebih dahulu."}), 503
        return render_template("error.html", message="Model belum di-training."), 503

    metadata = artifacts.songs_metadata
    if song_id not in metadata.index:
        if wants_json:
            return jsonify({"error": f"Lagu dengan ID {song_id} tidak ditemukan."}), 404
        return render_template("error.html", message=f"Lagu dengan ID {song_id} tidak ditemukan."), 404

    song_row = metadata.loc[song_id]

    try:
        similar_result = recommend_by_title(song_row[config.COLUMN_TITLE], artifacts, top_k=5)
        similar_songs = similar_result["recommendations"]
    except SongNotFoundError:
        similar_songs = []

    song = {
        "id": int(song_id),
        "title": song_row[config.COLUMN_TITLE],
        "artist": song_row[config.COLUMN_ARTIST],
        "emotion": song_row.get(config.COLUMN_EMOTION, "-"),
        "lyric": song_row[config.COLUMN_LYRIC],
        "reff": song_row.get(config.COLUMN_REFF, ""),
    }

    if wants_json:
        return jsonify({"success": True, "song": song, "similar_songs": similar_songs})

    return render_template("song_detail.html", song=song, similar_songs=similar_songs)


@app.errorhandler(404)
def not_found(_error):
    return render_template("error.html", message="Halaman tidak ditemukan."), 404


@app.errorhandler(500)
def server_error(_error):
    return render_template("error.html", message="Terjadi kesalahan pada server."), 500


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------
@app.route("/recommend/song", methods=["GET"])
def recommend_song_info():
    """Dokumentasi ringkas endpoint rekomendasi berdasarkan judul lagu."""
    return jsonify(
        {
            "endpoint": "/recommend/song",
            "method": "POST",
            "description": "Rekomendasi Top-5 lagu berdasarkan kemiripan judul lagu (Mode 1).",
            "body_example": {"title": "Akad", "top_k": 5},
        }
    )


@app.route("/recommend/song", methods=["POST"])
def recommend_song():
    """Mode 1: Rekomendasi berdasarkan judul lagu.

    Body JSON:
        {"title": "<judul lagu>", "top_k": 5 (opsional)}
    """
    artifacts = _get_artifacts_or_none()
    if artifacts is None:
        return jsonify({"error": "Model belum tersedia. Jalankan training/train_model.py terlebih dahulu."}), 503

    payload = request.get_json(silent=True) or {}
    title = payload.get("title", "").strip()
    top_k = int(payload.get("top_k", config.TOP_K_RECOMMENDATIONS))

    if not title:
        return jsonify({"error": "Parameter 'title' wajib diisi."}), 400

    try:
        result = recommend_by_title(title, artifacts, top_k=top_k)
        return jsonify({"success": True, **result})
    except SongNotFoundError as exc:
        return jsonify({"success": False, "error": str(exc), "suggestions": exc.suggestions}), 404
    except Exception as exc:  # noqa: BLE001
        logger.exception("Kesalahan pada /recommend/song")
        return jsonify({"success": False, "error": f"Terjadi kesalahan: {exc}"}), 500


@app.route("/recommend/text", methods=["GET"])
def recommend_text_info():
    """Dokumentasi ringkas endpoint rekomendasi berdasarkan kalimat pengguna."""
    return jsonify(
        {
            "endpoint": "/recommend/text",
            "method": "POST",
            "description": "Rekomendasi Top-5 lagu berdasarkan kemiripan kalimat/perasaan pengguna (Mode 2).",
            "body_example": {"text": "Aku lagi sedih karena baru putus", "top_k": 5},
        }
    )


@app.route("/recommend/text", methods=["POST"])
def recommend_text():
    """Mode 2: Rekomendasi berdasarkan kalimat pengguna (NLP).

    Body JSON:
        {"text": "<kalimat pengguna>", "top_k": 5 (opsional)}
    """
    artifacts = _get_artifacts_or_none()
    if artifacts is None:
        return jsonify({"error": "Model belum tersedia. Jalankan training/train_model.py terlebih dahulu."}), 503

    payload = request.get_json(silent=True) or {}
    text = payload.get("text", "").strip()
    top_k = int(payload.get("top_k", config.TOP_K_RECOMMENDATIONS))

    if not text:
        return jsonify({"error": "Parameter 'text' wajib diisi."}), 400

    try:
        result = recommend_by_text(text, artifacts, top_k=top_k)
        return jsonify({"success": True, **result})
    except EmptyQueryError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except Exception as exc:  # noqa: BLE001
        logger.exception("Kesalahan pada /recommend/text")
        return jsonify({"success": False, "error": f"Terjadi kesalahan: {exc}"}), 500


@app.route("/songs", methods=["GET"])
def songs():
    """Mengembalikan daftar seluruh lagu pada dataset (id, title, artist)."""
    artifacts = _get_artifacts_or_none()
    if artifacts is None:
        return jsonify({"error": "Model belum tersedia. Jalankan training/train_model.py terlebih dahulu."}), 503

    return jsonify({"success": True, "total": len(artifacts.songs_metadata), "songs": get_song_list(artifacts.songs_metadata)})


@app.route("/api/dataset-stats", methods=["GET"])
def dataset_stats():
    """Statistik dataset (untuk ditampilkan di halaman Home via AJAX jika diperlukan)."""
    artifacts = _get_artifacts_or_none()
    if artifacts is None:
        return jsonify({"error": "Model belum tersedia."}), 503

    summary = analyze_dataset(artifacts.songs_metadata, lyric_column=config.COLUMN_LYRIC)
    return jsonify(summary)


if __name__ == "__main__":
    if not is_model_available():
        logger.warning(
            "Model belum tersedia. Jalankan 'python training/train_model.py' "
            "sebelum menggunakan fitur rekomendasi."
        )
    # debug=False sebagai default produksi. Ubah ke True secara manual saat
    # melakukan pengembangan lebih lanjut apabila diperlukan auto-reload.
    app.run(debug=False, host="0.0.0.0", port=5000)
