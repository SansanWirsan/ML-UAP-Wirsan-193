"""Mengunduh dataset dan bobot model dari Google Drive ke flask_isu/data/ jika belum tersedia."""
import os
import sys
import gdown

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "flask_isu", "data")

FILES = [
    ("berita_berlabel.csv", "1S-qzRUl2EVtvKb4tZqo2Q-bTINts5S7Q", 1_000_000),
    ("BiLSTM.pt", "1GV9av729_OyaR7-kRv7_cWCPl6yPEqVI", 1_000_000),
    ("IndoBERT.pt", "1OPn4GYQJfIb-VoroIyg-iT1WkVbxf9xu", 10_000_000),
]


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    for filename, file_id, min_bytes in FILES:
        dest = os.path.join(DATA_DIR, filename)
        if os.path.exists(dest) and os.path.getsize(dest) >= min_bytes:
            print(f"[SKIP] {filename} sudah tersedia ({os.path.getsize(dest) / 1e6:.1f} MB)")
            continue
        if os.path.exists(dest):
            print(f"[RETRY] {filename} terlalu kecil / tidak lengkap, mengunduh ulang...")
            os.remove(dest)
        print(f"[DOWNLOAD] Mengunduh {filename} dari Google Drive...")
        url = f"https://drive.google.com/uc?id={file_id}"
        out = gdown.download(url, dest, quiet=False)
        if not out or not os.path.exists(dest) or os.path.getsize(dest) < min_bytes:
            print(f"[ERROR] Gagal mengunduh {filename}. Pastikan akses Google Drive disetel ke 'Anyone with the link'.")
            sys.exit(1)
        print(f"[OK] {filename} berhasil diunduh ({os.path.getsize(dest) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
