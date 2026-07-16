"""Konfigurasi logging terpusat untuk seluruh aplikasi."""

from __future__ import annotations

import logging
import sys


def setup_logger(name: str = "song_recommender", level: int = logging.INFO) -> logging.Logger:
    """Membuat dan mengonfigurasi logger dengan format yang konsisten.

    Args:
        name: Nama logger.
        level: Level logging (default INFO).

    Returns:
        Instance logging.Logger yang telah dikonfigurasi.
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        # Hindari duplikasi handler jika logger sudah pernah dikonfigurasi.
        return logger

    logger.setLevel(level)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    logger.propagate = False
    return logger
