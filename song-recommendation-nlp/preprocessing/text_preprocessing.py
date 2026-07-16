"""
Modul Text Preprocessing untuk Bahasa Indonesia.

Modul ini berisi seluruh tahapan pembersihan dan normalisasi teks yang
digunakan secara konsisten baik saat training model maupun saat memproses
query pengguna pada saat inference. Konsistensi ini penting agar representasi
TF-IDF antara lirik lagu (data training) dan kalimat pengguna (data inference)
berada pada ruang vektor yang sama.

Tahapan pipeline (urut sesuai eksekusi):
    1. Case Folding (lowercase)
    2. Remove HTML
    3. Remove URL
    4. Remove Mention (@user)
    5. Remove Hashtag (#tag)
    6. Remove Emoji
    7. Remove Number
    8. Remove Punctuation
    9. Remove Special Character
    10. Remove Extra Space
    11. Normalisasi Kata (slang -> baku)
    12. Tokenization
    13. Stopword Removal Bahasa Indonesia
    14. Stemming Bahasa Indonesia (Sastrawi)

Kelas utama yang diekspos: `TextPreprocessor`.
"""

from __future__ import annotations

import logging
import re
import string
from functools import lru_cache
from typing import List

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Kamus normalisasi kata tidak baku (slang) -> kata baku.
# Daftar ini bersifat non-exhaustive, difokuskan pada kata yang sering
# muncul pada lirik lagu populer Indonesia dan bahasa percakapan sehari-hari.
# ---------------------------------------------------------------------------
SLANG_NORMALIZATION = {
    "gak": "tidak",
    "ga": "tidak",
    "nggak": "tidak",
    "ngga": "tidak",
    "tdk": "tidak",
    "tak": "tidak",
    "gk": "tidak",
    "yg": "yang",
    "yang": "yang",
    "dgn": "dengan",
    "dg": "dengan",
    "utk": "untuk",
    "untk": "untuk",
    "sm": "sama",
    "sma": "sama",
    "km": "kamu",
    "kmu": "kamu",
    "kau": "kamu",
    "elu": "kamu",
    "lu": "kamu",
    "gw": "aku",
    "gue": "aku",
    "gua": "aku",
    "w": "aku",
    "aq": "aku",
    "sy": "saya",
    "sdh": "sudah",
    "udh": "sudah",
    "udah": "sudah",
    "blm": "belum",
    "belom": "belum",
    "jd": "jadi",
    "jgn": "jangan",
    "jngn": "jangan",
    "krn": "karena",
    "krna": "karena",
    "karna": "karena",
    "tp": "tapi",
    "tpi": "tapi",
    "cinta": "cinta",
    "sayang": "sayang",
    "kmrn": "kemarin",
    "skrg": "sekarang",
    "skrng": "sekarang",
    "trs": "terus",
    "bgt": "banget",
    "bngt": "banget",
    "bener": "benar",
    "emg": "memang",
    "emang": "memang",
    "gimana": "bagaimana",
    "gmn": "bagaimana",
    "knp": "kenapa",
    "napa": "kenapa",
    "kpn": "kapan",
    "dmn": "dimana",
    "org": "orang",
    "orng": "orang",
    "sm2": "sama-sama",
    "pdhl": "padahal",
    "padahal": "padahal",
    "galau": "gundah",
    "baper": "bawa perasaan",
    "php": "pemberi harapan palsu",
    "move on": "melupakan",
    "moveon": "melupakan",
    "kzl": "kesal",
    "kesel": "kesal",
    "sedih2": "sedih",
    "senyum2": "senyum",
    "bhagia": "bahagia",
    "seneng": "senang",
    "seneng2": "senang",
    "cntai": "cintai",
    "kangen": "rindu",
    "kngen": "rindu",
    "putus": "berpisah",
}

_HTML_PATTERN = re.compile(r"<.*?>")
_URL_PATTERN = re.compile(r"http\S+|www\.\S+")
_MENTION_PATTERN = re.compile(r"@\w+")
_HASHTAG_PATTERN = re.compile(r"#\w+")
_EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F300-\U0001F5FF"  # symbols & pictographs
    "\U0001F680-\U0001F6FF"  # transport & map symbols
    "\U0001F1E0-\U0001F1FF"  # flags
    "\U00002700-\U000027BF"
    "\U0001F900-\U0001F9FF"
    "\U00002600-\U000026FF"
    "]+",
    flags=re.UNICODE,
)
_NUMBER_PATTERN = re.compile(r"\d+")
_MULTISPACE_PATTERN = re.compile(r"\s+")
_PUNCTUATION_TABLE = str.maketrans(string.punctuation, " " * len(string.punctuation))


class TextPreprocessor:
    """Pipeline preprocessing teks Bahasa Indonesia yang dapat digunakan ulang.

    Menggunakan Sastrawi untuk stopword removal dan stemming. Factory Sastrawi
    di-cache pada level kelas agar proses inisialisasi kamus kata dasar hanya
    dilakukan sekali (biaya inisialisasi Sastrawi relatif besar).
    """

    def __init__(self, use_stemming: bool = True, use_normalization: bool = True) -> None:
        self.use_stemming = use_stemming
        self.use_normalization = use_normalization
        self._stemmer = self._build_stemmer()
        self._stopwords = self._build_stopwords()

    @staticmethod
    @lru_cache(maxsize=1)
    def _build_stemmer():
        logger.info("Menginisialisasi Sastrawi Stemmer...")
        factory = StemmerFactory()
        return factory.create_stemmer()

    @staticmethod
    @lru_cache(maxsize=1)
    def _build_stopwords() -> frozenset:
        logger.info("Menginisialisasi Sastrawi Stopword Remover...")
        factory = StopWordRemoverFactory()
        stopwords = set(factory.get_stop_words())
        # Tambahan stopword khusus domain lirik lagu yang tidak terlalu
        # informatif untuk membedakan makna/emosi antar lagu.
        extra_stopwords = {
            "oh", "ooh", "woo", "yeah", "eh", "la", "na", "oo", "aa",
            "reff", "chorus", "verse", "intro", "outro", "bridge",
        }
        return frozenset(stopwords | extra_stopwords)

    # ------------------------------------------------------------------
    # Tahapan individual (dibuat publik agar mudah diuji satu per satu)
    # ------------------------------------------------------------------
    @staticmethod
    def case_folding(text: str) -> str:
        """Case Folding: mengubah seluruh teks menjadi huruf kecil."""
        return text.lower()

    @staticmethod
    def remove_html(text: str) -> str:
        """Menghapus tag HTML seperti <br>, <p>, dsb."""
        return _HTML_PATTERN.sub(" ", text)

    @staticmethod
    def remove_url(text: str) -> str:
        """Menghapus URL (http://, https://, www.)."""
        return _URL_PATTERN.sub(" ", text)

    @staticmethod
    def remove_mention(text: str) -> str:
        """Menghapus mention gaya media sosial (@username)."""
        return _MENTION_PATTERN.sub(" ", text)

    @staticmethod
    def remove_hashtag(text: str) -> str:
        """Menghapus hashtag (#topik)."""
        return _HASHTAG_PATTERN.sub(" ", text)

    @staticmethod
    def remove_emoji(text: str) -> str:
        """Menghapus karakter emoji/simbol unicode."""
        return _EMOJI_PATTERN.sub(" ", text)

    @staticmethod
    def remove_number(text: str) -> str:
        """Menghapus seluruh karakter angka."""
        return _NUMBER_PATTERN.sub(" ", text)

    @staticmethod
    def remove_punctuation(text: str) -> str:
        """Menghapus tanda baca (titik, koma, tanda seru, dll)."""
        return text.translate(_PUNCTUATION_TABLE)

    @staticmethod
    def remove_special_character(text: str) -> str:
        """Menghapus karakter khusus non alfabet/spasi (mis. simbol musik)."""
        return re.sub(r"[^a-zA-Z\s]", " ", text)

    @staticmethod
    def remove_extra_space(text: str) -> str:
        """Merapikan spasi berlebih menjadi satu spasi dan trim di ujung."""
        return _MULTISPACE_PATTERN.sub(" ", text).strip()

    @staticmethod
    def normalize_slang(text: str) -> str:
        """Normalisasi kata tidak baku/slang menjadi bentuk baku.

        Dilakukan berbasis token agar penggantian tepat pada seluruh kata,
        bukan substring parsial.
        """
        tokens = text.split()
        normalized = [SLANG_NORMALIZATION.get(tok, tok) for tok in tokens]
        return " ".join(normalized)

    def tokenize(self, text: str) -> List[str]:
        """Tokenization: memecah kalimat menjadi daftar token/kata."""
        return text.split()

    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """Stopword Removal Bahasa Indonesia menggunakan kamus Sastrawi."""
        return [tok for tok in tokens if tok not in self._stopwords and len(tok) > 1]

    def stem_tokens(self, tokens: List[str]) -> List[str]:
        """Stemming Bahasa Indonesia menggunakan algoritma Sastrawi.

        Catatan performa: Sastrawi men-stem per kata. Untuk korpus besar,
        idealnya dilakukan stemming pada kalimat gabungan sekali panggil,
        namun di sini kita stem per-token agar bisa dikombinasikan dengan
        stopword removal secara eksplisit dan mudah ditelusuri.
        """
        return [self._stemmer.stem(tok) if tok else tok for tok in tokens]

    # ------------------------------------------------------------------
    # Pipeline utama
    # ------------------------------------------------------------------
    def preprocess(self, text: str) -> str:
        """Menjalankan seluruh pipeline preprocessing pada satu teks.

        Args:
            text: Teks mentah (lirik lagu atau kalimat pengguna).

        Returns:
            Teks bersih hasil preprocessing, siap digunakan sebagai input
            TF-IDF Vectorizer.
        """
        if not isinstance(text, str) or not text.strip():
            return ""

        cleaned = text
        cleaned = self.case_folding(cleaned)
        cleaned = self.remove_html(cleaned)
        cleaned = self.remove_url(cleaned)
        cleaned = self.remove_mention(cleaned)
        cleaned = self.remove_hashtag(cleaned)
        cleaned = self.remove_emoji(cleaned)
        cleaned = self.remove_number(cleaned)
        cleaned = self.remove_punctuation(cleaned)
        cleaned = self.remove_special_character(cleaned)
        cleaned = self.remove_extra_space(cleaned)

        if self.use_normalization:
            cleaned = self.normalize_slang(cleaned)

        tokens = self.tokenize(cleaned)
        tokens = self.remove_stopwords(tokens)

        if self.use_stemming:
            tokens = self.stem_tokens(tokens)

        return " ".join(tokens).strip()

    def preprocess_batch(self, texts: List[str]) -> List[str]:
        """Menjalankan pipeline preprocessing untuk banyak teks sekaligus."""
        return [self.preprocess(t) for t in texts]


def get_preprocessor(use_stemming: bool = True, use_normalization: bool = True) -> TextPreprocessor:
    """Factory function untuk mendapatkan instance TextPreprocessor.

    Digunakan agar seluruh bagian aplikasi (training & inference) memakai
    konfigurasi preprocessing yang identik.
    """
    return TextPreprocessor(use_stemming=use_stemming, use_normalization=use_normalization)
