# UAS Pembelajaran Mesin — Pipeline Klasifikasi VTuber 1B yang Reproducible

Proyek individual (UAS ML, 5 INF C). Seluruh alur — audit data → split → validasi silang → pemilihan model →
evaluasi test **satu kali** → analisis galat — dijalankan dari satu konfigurasi (`config.yaml`) dengan seed
tetap, sehingga orang lain dapat mengulang dan mendapatkan angka yang sama pada data yang sama.

## 1. Ringkasan proyek

Rumusan lengkap (tujuan, unit analisis, fitur, target, pengguna, keputusan yang dibantu) ada di
[`reports/rumusan_proyek.md`](reports/rumusan_proyek.md). Model card: [`reports/model_card.md`](reports/model_card.md).

## 2. Struktur folder

```
uas-vtuber-ml/
├── README.md                  ← Anda di sini
├── config.yaml                ← satu-satunya tempat parameter (seed, fitur, split, CV, model)
├── requirements.txt           ← versi pustaka (diuji pada Python 3.12.3)
├── requirements-dev.txt       ← + pytest, nbconvert, ipykernel
├── run.py                     ← `python run.py all`
├── data/
│   ├── README.md              ← CARA memperoleh data (tanpa membagikan data)
│   ├── raw/                   ← data mentah/tabel siap-model (tidak di-commit, tidak dikumpulkan)
│   ├── interim/               ← antara (opsional)
│   └── processed/             ← train.csv & test.csv hasil split (dibuat otomatis)
├── notebooks/
│   ├── 01_eksplorasi_data.ipynb        ← eksplorasi saja, tanpa pemodelan
│   └── NIM_Nama_P14_TugasML.ipynb      ← notebook asesmen (rename: NIM_Nama_P14_TugasML)
├── src/uas_ml/                ← kode: config, env, data, pipeline, evaluate, error_analysis, run_experiment
├── tests/                     ← uji asap pada data sintetis
├── outputs/
│   ├── tables/                ← CSV hasil (cv_summary, test_metrics, error_*, audit_*)
│   ├── figures/               ← PNG (cv_boxplot, confusion_matrix_test)
│   ├── logs/                  ← environment.json (versi+seed+hash data), run.log, selected_model.json
│   └── models/                ← (opsional) model tersimpan
├── reports/                   ← rumusan_proyek, model_card, draft_metode_hasil, claim_evidence_matrix, ai_usage_log
└── scripts/                   ← check_placeholders.py, make_zip.py
```

## 3. Menjalankan ulang

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# 1) siapkan data/raw/dataset.csv  → ikuti data/README.md
# 2) isi fitur & kolom di config.yaml (numeric_features, categorical_features, target, group_column, ...)
python run.py all                  # audit → split → cv → final
```

Urutan tahap (tiap tahap membaca **berkas** dari tahap sebelumnya, bukan variabel di memori):

| Tahap | Perintah | Membaca | Menulis |
|---|---|---|---|
| audit | `python run.py audit` | `data/raw/dataset.csv` | `outputs/tables/audit_*.csv` |
| split | `python run.py split` | data mentah | `data/processed/{train,test}.csv`, `split_summary.csv` |
| cv | `python run.py cv` | **hanya** `train.csv` | `cv_fold_scores.csv`, `cv_summary.csv`, `cv_folds.csv`, `selected_model.json`, `cv_boxplot.png` |
| final | `python run.py final` | `train.csv`, `test.csv`, `selected_model.json` | `test_metrics.csv`, `test_predictions.csv`, `error_*.csv`, `analisis_kesalahan_draft.csv`, `confusion_matrix_test.png` |

Notebook: buka `notebooks/241730088_MuhamadAbyanYusuf_P14.ipynb` → **Restart & Run All**. Notebook memanggil fungsi yang sama dengan CLI,
sehingga hasil keduanya identik. Di Colab: unggah folder proyek, jalankan `%pip install -r requirements.txt` di sel pertama.

Uji kode: `pip install -r requirements-dev.txt && pytest -q`.

## 4. Jaminan reproduksibilitas

- **Seed:** satu `seed` di `config.yaml`; dipakai untuk split, CV, semua estimator (`random_state`), dan bootstrap. `env.set_seed` juga mengatur `random`/`numpy`.
- **Versi:** `outputs/logs/environment.json` menyimpan versi Python, numpy, pandas, scikit-learn, scipy, matplotlib, PyYAML, joblib, commit git (bila ada), **SHA-256 berkas data**, ukuran data — otomatis tiap run.
- **Tanpa state tersembunyi:** semua praproses (imputasi, scaling, one-hot) berada di dalam `Pipeline` dan di-fit hanya pada data latih tiap fold; tahap berkomunikasi lewat berkas; paralelisme dimatikan (`n_jobs=1`) agar urutan tidak bergantung pada penjadwalan.
- **Fold identik:** semua model dinilai pada fold yang sama (`outputs/tables/cv_folds.csv`); split per `group_column` (siaran) mencegah potongan siaran yang sama berada di train dan test.
- **Test dipakai sekali:** `outputs/logs/TEST_SUDAH_DIEVALUASI.lock` menyimpan sidik jari prosedur (config + data + model terpilih). Menjalankan ulang dengan prosedur **identik** diizinkan (Restart & Run All); mengubah apa pun setelah test dilihat ditolak. Gunakan `--allow-retest` hanya bila sengaja memulai ulang, dan **catat alasannya** di laporan.
- **Determinisme diuji:** `tests/test_smoke.py` menjalankan seluruh alur dua kali dan membandingkan tabel hasil.

## 5. Sitasi & lisensi

- Data: *VTuber 1B: Large-scale Live Chat and Moderation Events Dataset* (holodata, 2022) — lisensi data **ODC-PDDL**; kode dataset MIT. https://holodata.org/vtuber-1b
- Pustaka: scikit-learn (Pedregosa dkk., 2011, *JMLR* 12:2825–2830), pandas, NumPy, matplotlib.
- Kode proyek ini: MIT
