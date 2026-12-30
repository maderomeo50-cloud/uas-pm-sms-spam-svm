# Klasifikasi Pesan Singkat (SMS) Spam Menggunakan LinearSVC

Proyek UAS Pembelajaran Mesin (lanjutan UTS) untuk mengklasifikasikan SMS ke dalam kelas **ham** (normal) dan **spam** menggunakan `TfidfVectorizer` dan `LinearSVC` dalam satu `Pipeline` bebas *data leakage*, dibandingkan dengan `LogisticRegression`.

## Cara Menjalankan
```bash
py -m pip install -r requirements.txt
py train_eval.py
py cek_model.py