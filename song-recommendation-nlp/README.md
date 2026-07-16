1. Bahasa Pemrograman

Python 3.12 (backend, preprocessing, training, evaluasi)
HTML, CSS, JavaScript (frontend)

2. Framework, Library, API, dkk
   KategoriYang dipakaiWeb FrameworkFlaskFrontendBootstrap 5 (CDN)NLP klasikTF-IDF & Cosine Similarity dari scikit-learnStemming/Stopword Bahasa IndonesiaSastrawiData handlingpandas, numpyModel persistencejoblibVisualisasimatplotlib, wordcloud
   Tidak ada API eksternal (semua model dilatih & dijalankan lokal, tidak memanggil LLM/API pihak ketiga) — ini penting kamu tekankan karena soal awal minta "jangan pakai LLM".
3. Fungsi dan Fitur Proyek

Analisis dataset otomatis (EDA) sebelum training
Pipeline preprocessing teks Bahasa Indonesia (14 tahap)
Training model TF-IDF + Cosine Similarity, tersimpan sebagai .pkl
Mode 1: rekomendasi lagu berdasarkan judul lagu
Mode 2: rekomendasi lagu berdasarkan kalimat/perasaan bebas (NLP)
Halaman detail lagu (lirik lengkap + lagu mirip)
Visualisasi dataset (word cloud, distribusi emosi, dsb.)
Evaluasi otomatis (Precision@K, Recall@K)
REST API (bisa dites lewat curl/Postman)

4. Kelebihan Proyek

Pipeline preprocessing modular dan dipakai ulang secara identik antara training & inference — konsisten secara matematis
Tidak ada training ulang tiap request (model di-cache di memori) → cepat
Struktur kode rapi & modular (mudah dikembangkan/diaudit)
Ada logging & error handling eksplisit (bukan except: pass)
Ada pengujian otomatis (tests/test_app.py)
Metode 100% explainable (bisa dijelaskan matematisnya, beda dengan black-box deep learning)

5. Kekurangan Proyek (jujurkan ini, dosen suka lihat kesadaran diri)

Skor similarity relatif rendah secara absolut (0.1–0.3) karena dataset kecil (361 lagu) dan vocabulary terbatas — TF-IDF sensitif terhadap ukuran korpus
Tidak menangkap makna semantik, hanya kemiripan kata literal (kelemahan bawaan TF-IDF, beda dengan Word2Vec/Transformer)
Kamus normalisasi slang (SLANG_NORMALIZATION) masih manual & terbatas, belum menutupi semua variasi bahasa gaul
Stemming Sastrawi dilakukan per-token → agak lambat untuk dataset besar (training ke-361 lagu ± 1 menit)
Flask dijalankan dengan development server, bukan production-ready (perlu Gunicorn/WSGI kalau mau deploy)
Similarity matrix disimpan penuh (n x n) → tidak scalable kalau dataset sampai puluhan ribu lagu (butuh pendekatan approximate nearest neighbor)
Evaluasi Precision/Recall memakai proxy label emosi, bukan feedback pengguna asli, jadi belum tentu 100% merepresentasikan relevansi sebenarnya

6. Dataset (Link)
   Ini yang perlu kamu isi sendiri — file indo-song-emot.csv yang kamu upload ke aku tidak menyertakan sumber/link asalnya. Kalau kamu dapat file ini dari suatu tempat (Kaggle, GitHub, dataset pribadi hasil scraping), cantumkan link itu di README. Kalau ini dataset buatanmu sendiri, tulis saja "Dataset dikumpulkan/disusun secara mandiri oleh penulis."
7. Penjelasan Dataset

361 lagu Indonesia, 5 kolom relevan: title, artist, full (lirik lengkap), reff (cuplikan reff), emotion (label: bahagia/sedih/marah/takut)
Distribusi label: sedih (151), bahagia (130), marah (47), takut (33) — tidak seimbang, bisa disebut sebagai catatan tambahan di kekurangan
Tidak ada missing value, ada 4 judul duplikat (ditangani otomatis saat training)
