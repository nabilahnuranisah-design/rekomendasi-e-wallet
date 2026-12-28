# Rekomendasi E-Wallet (Cosine Similarity)

Aplikasi sistem pendukung keputusan berbasis **Gradio** untuk merekomendasikan e-wallet (**DANA**, **OVO**, **GoPay**, **ShopeePay**), mencocokkan preferensi pengguna dengan 20 narasumber, serta membandingkan kecocokan antar-teman.

## Isi Repositori
- `PROJECT_DATA_ANALYTIC.ipynb` — Notebook Google Colab berisi logika *hybrid scoring* (rating pengguna, Cosine Similarity, dan rata-rata ulasan), pengaturan *dark/light mode*, serta antarmuka Gradio.
- `rekomendasi_ewallet_20_narasumber-v3.xlsx` — Dataset utama proyek.
- `README.md` — Dokumentasi singkat repositori.

## Cara Menjalankan
1. Buka `PROJECT_DATA_ANALYTIC.ipynb` di **Google Colab**.
2. Unggah `rekomendasi_ewallet_20_narasumber-v3.xlsx` ke panel **Files** di Colab (atau sesuaikan *path* pada fungsi pembaca file di notebook).
3. Jalankan seluruh sel hingga antarmuka Gradio muncul.

## Catatan Pengumpulan & Akses
- Tautan repositori utama: `https://github.com/nabilahnuranisah-design/rekomendasi-e-wallet`
- Tautan `*.gradio.live` bersifat sementara dan hanya aktif selama sesi Colab berjalan.
- Alamat GitHub Pages (`*.github.io`) hanya untuk halaman statis dan tidak menjalankan *backend* Python/Gradio.
- Untuk demo yang bisa diakses tanpa membuka Colab, pindahkan logika Gradio ke **Hugging Face Spaces** (`app.py`, `requirements.txt`, dan file Excel).
