"""
Pengujian sederhana untuk memastikan seluruh komponen utama aplikasi
berfungsi dengan benar: preprocessing, model loading, kedua mode
rekomendasi, dan endpoint Flask.

Jalankan dengan:
    python -m pytest tests/ -v

atau tanpa pytest:
    python tests/test_app.py
"""

from __future__ import annotations

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocessing.text_preprocessing import get_preprocessor  # noqa: E402
from recommendation.model_loader import is_model_available, load_artifacts  # noqa: E402
from recommendation.recommend_by_text import recommend_by_text  # noqa: E402
from recommendation.recommend_by_title import SongNotFoundError, recommend_by_title  # noqa: E402


def test_preprocessing_basic():
    pre = get_preprocessor()
    result = pre.preprocess("Aku GAK suka <b>html</b> http://a.com @user #tag 123 !!! 😀")
    assert "http" not in result
    assert "<b>" not in result
    assert "@user" not in result
    assert "#tag" not in result
    assert not any(ch.isdigit() for ch in result)
    print("test_preprocessing_basic OK ->", result)


def test_model_available():
    assert is_model_available(), "Model belum di-training. Jalankan training/train_model.py."
    print("test_model_available OK")


def test_recommend_by_title_valid():
    artifacts = load_artifacts()
    title = artifacts.songs_metadata.iloc[0]["title"]
    result = recommend_by_title(title, artifacts, top_k=5)
    assert len(result["recommendations"]) <= 5
    assert all(rec["title"] != title for rec in result["recommendations"])
    print("test_recommend_by_title_valid OK ->", title)


def test_recommend_by_title_invalid():
    artifacts = load_artifacts()
    try:
        recommend_by_title("judul lagu yang pasti tidak ada 12345", artifacts)
        raise AssertionError("Seharusnya melempar SongNotFoundError")
    except SongNotFoundError:
        print("test_recommend_by_title_invalid OK")


def test_recommend_by_text():
    artifacts = load_artifacts()
    result = recommend_by_text("Aku lagi sedih karena baru putus", artifacts, top_k=5)
    assert len(result["recommendations"]) <= 5
    assert result["clean_query"].strip() != ""
    print("test_recommend_by_text OK ->", result["clean_query"])


def test_flask_routes():
    import app as app_module

    client = app_module.app.test_client()

    assert client.get("/").status_code == 200
    assert client.get("/songs").status_code == 200

    songs = client.get("/songs").get_json()["songs"]
    sample_title = songs[0]["title"]

    r = client.post("/recommend/song", json={"title": sample_title})
    assert r.status_code == 200
    assert r.get_json()["success"] is True

    r = client.post("/recommend/text", json={"text": "aku lagi galau"})
    assert r.status_code == 200
    assert r.get_json()["success"] is True

    r = client.get(f"/song/{songs[0]['id']}")
    assert r.status_code == 200

    r = client.get("/song/999999")
    assert r.status_code == 404

    print("test_flask_routes OK")


if __name__ == "__main__":
    test_preprocessing_basic()
    test_model_available()
    test_recommend_by_title_valid()
    test_recommend_by_title_invalid()
    test_recommend_by_text()
    test_flask_routes()
    print("\nSeluruh pengujian berhasil (PASSED).")
