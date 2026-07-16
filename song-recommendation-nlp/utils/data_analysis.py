"""
Modul Analisis Dataset.

Melakukan eksplorasi data otomatis (EDA) sebelum proses training, meliputi:
    - Jumlah data & atribut
    - Tipe data setiap kolom
    - Missing value
    - Duplicate data
    - Distribusi label emosi
    - Statistik panjang lirik
    - Ringkasan kualitas dataset

Hasil analisis dikembalikan sebagai dictionary agar mudah dipakai ulang,
baik ditampilkan di terminal saat training maupun ditampilkan di halaman web.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

import pandas as pd

logger = logging.getLogger(__name__)


def analyze_dataset(df: pd.DataFrame, lyric_column: str = "full") -> Dict[str, Any]:
    """Menganalisis kualitas dan karakteristik dataset lagu.

    Args:
        df: DataFrame dataset lagu.
        lyric_column: Nama kolom yang berisi lirik lengkap untuk dianalisis
            panjang teksnya.

    Returns:
        Dictionary berisi ringkasan statistik dataset.
    """
    n_rows, n_cols = df.shape

    missing_per_column = df.isnull().sum().to_dict()
    total_missing = int(df.isnull().sum().sum())

    duplicate_rows = int(df.duplicated().sum())
    duplicate_titles = 0
    if "title" in df.columns:
        duplicate_titles = int(df["title"].duplicated().sum())

    dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}

    emotion_distribution: Dict[str, int] = {}
    if "emotion" in df.columns:
        emotion_distribution = df["emotion"].value_counts().to_dict()

    lyric_length_stats: Dict[str, float] = {}
    if lyric_column in df.columns:
        lengths = df[lyric_column].fillna("").astype(str).str.split().str.len()
        lyric_length_stats = {
            "min": int(lengths.min()) if not lengths.empty else 0,
            "max": int(lengths.max()) if not lengths.empty else 0,
            "mean": round(float(lengths.mean()), 2) if not lengths.empty else 0.0,
            "median": float(lengths.median()) if not lengths.empty else 0.0,
            "std": round(float(lengths.std()), 2) if not lengths.empty else 0.0,
        }

    empty_lyrics = 0
    if lyric_column in df.columns:
        empty_lyrics = int((df[lyric_column].fillna("").astype(str).str.strip() == "").sum())

    quality_notes = []
    if total_missing > 0:
        quality_notes.append(f"Terdapat {total_missing} nilai kosong (missing value) pada dataset.")
    if duplicate_rows > 0:
        quality_notes.append(f"Terdapat {duplicate_rows} baris duplikat penuh.")
    if duplicate_titles > 0:
        quality_notes.append(f"Terdapat {duplicate_titles} judul lagu yang duplikat.")
    if empty_lyrics > 0:
        quality_notes.append(f"Terdapat {empty_lyrics} lirik kosong setelah dibersihkan.")
    if not quality_notes:
        quality_notes.append("Dataset bersih: tidak ditemukan missing value maupun duplikasi signifikan.")

    summary: Dict[str, Any] = {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "columns": list(df.columns),
        "dtypes": dtypes,
        "missing_per_column": {k: int(v) for k, v in missing_per_column.items()},
        "total_missing": total_missing,
        "duplicate_rows": duplicate_rows,
        "duplicate_titles": duplicate_titles,
        "emotion_distribution": emotion_distribution,
        "lyric_length_stats": lyric_length_stats,
        "empty_lyrics": empty_lyrics,
        "quality_notes": quality_notes,
    }

    return summary


def print_analysis_report(summary: Dict[str, Any]) -> None:
    """Mencetak laporan analisis dataset dengan format yang mudah dibaca."""
    print("=" * 70)
    print("LAPORAN ANALISIS DATASET")
    print("=" * 70)
    print(f"Jumlah data (baris)   : {summary['n_rows']}")
    print(f"Jumlah atribut (kolom): {summary['n_cols']}")
    print(f"Nama kolom            : {', '.join(summary['columns'])}")
    print("-" * 70)
    print("Tipe data per kolom:")
    for col, dtype in summary["dtypes"].items():
        print(f"  - {col}: {dtype}")
    print("-" * 70)
    print(f"Total missing value   : {summary['total_missing']}")
    for col, val in summary["missing_per_column"].items():
        if val > 0:
            print(f"  - {col}: {val} missing")
    print(f"Baris duplikat        : {summary['duplicate_rows']}")
    print(f"Judul duplikat        : {summary['duplicate_titles']}")
    print(f"Lirik kosong          : {summary['empty_lyrics']}")
    print("-" * 70)
    if summary["emotion_distribution"]:
        print("Distribusi label emosi:")
        for label, count in summary["emotion_distribution"].items():
            print(f"  - {label}: {count}")
    print("-" * 70)
    if summary["lyric_length_stats"]:
        stats = summary["lyric_length_stats"]
        print("Statistik panjang lirik (jumlah kata):")
        print(f"  - Min    : {stats['min']}")
        print(f"  - Max    : {stats['max']}")
        print(f"  - Mean   : {stats['mean']}")
        print(f"  - Median : {stats['median']}")
        print(f"  - Std    : {stats['std']}")
    print("-" * 70)
    print("Catatan kualitas dataset:")
    for note in summary["quality_notes"]:
        print(f"  - {note}")
    print("=" * 70)
