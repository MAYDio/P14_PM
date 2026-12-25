# Cara memperoleh data (tanpa membagikan data)

**Data tidak disertakan di repositori maupun di berkas pengumpulan.** Alasan: ukuran (edisi penuh ±47 GB),
lisensi/ketentuan sumber, dan kehati-hatian privasi. Orang lain mengunduh sendiri dari sumber resmi.

## Sumber resmi

| Item | Keterangan (dari halaman proyek VTuber 1B) |
|---|---|
| Nama | VTuber 1B — kumpulan >1 miliar live chat, superchat, dan moderation event dari live stream VTuber di YouTube |
| Kaggle (edisi penuh) | https://www.kaggle.com/uetchy/vtuber-livechat |
| Kaggle (edisi Elements) | dataset TERPISAH: `uetchy/vtuber-livechat-elements` |
| Situs | https://holodata.org/vtuber-1b |
| Lisensi | **Data: ODC Public Domain Dedication and Licence (PDDL)**; kode: MIT |
| Privasi | Nama penulis chat & foto profil **dihapus**; `authorChannelId` di-**hash SHA-1** dengan salt |
| Tujuan | Dataset untuk keperluan akademik/NLP |

Edisi yang relevan:

| Edisi | Ukuran | Isi |
|---|---|---|
| **VTuber 1B Elements** | ±2 MB | `channels.csv`, `chat_stats.csv`, `superchat_stats.csv` (cocok untuk eksplorasi/statistik) |
| **VTuber 1B** | ±47 GB | `chats_%Y-%m.parquet`, `superchats_%Y-%m.parquet`, `deletion_events.parquet`, `ban_events.parquet` |
| VTuber 1B Complete | — | hanya untuk peneliti/organisasi yang disetujui admin — **jangan dipakai tanpa izin** |

## Mengunduh

```bash
pip install kaggle
# letakkan token Kaggle Anda di ~/.kaggle/kaggle.json (JANGAN di folder proyek, JANGAN di-commit)
# Edisi Elements (kecil, berisi channels.csv, chat_stats.csv, superchat_stats.csv) = dataset terpisah:
kaggle datasets download -d uetchy/vtuber-livechat-elements -p data/raw/ --unzip
# Edisi penuh (47 GB): lihat daftar berkas dulu, unduh per-berkas
kaggle datasets files uetchy/vtuber-livechat
kaggle datasets download -d uetchy/vtuber-livechat -f <nama_berkas> -p data/raw/
```

Hindari mengunduh seluruh 47 GB bila tidak perlu: unduh **beberapa bulan** yang dibutuhkan saja.
Nama kolom pada berkas parquet **harus Anda cek sendiri** (`pd.read_parquet(f).columns`) sebelum menyusun fitur.

## Menyusun `data/raw/dataset.csv` (edisi Elements)

Setelah `channels.csv`, `chat_stats.csv`, `superchat_stats.csv` ada di `data/raw/`:

```bash
python scripts/build_dataset.py            # opsi: --quantile 0.75 --min-chats-next 500
```

Skrip menggabungkan ketiga berkas (kanal × bulan), membuat fitur bulan t, dan label dari tingkat penghapusan chat bulan t+1.
Ringkasan hasil (jumlah baris/kanal, ambang, proporsi kelas, rentang periode) ditulis ke `data/raw/dataset_meta.json`.
Kontrak kolom: `row_id` (unik), `channelId` (grup split), `period`, fitur numerik/kategorikal sesuai `config.yaml`, `target` (`tinggi`/`rendah`).

## Aturan privasi & etika

- Jangan menaruh teks chat mentah, ID penulis (walau ter-hash), atau cuplikan yang bisa melacak individu di laporan, notebook, atau zip.
- Jangan mencoba mengidentifikasi ulang (de-anonymize) penulis chat.
- Jangan membagikan `data/raw/` ke pihak lain; arahkan mereka ke tautan resmi di atas.
- Kredensial (`kaggle.json`, token) dilarang ada di repositori/notebook.
