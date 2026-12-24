"""Menambah nama media dan tanggal berita ke data, tanpa mengubah core.py."""
import os, re
from urllib.parse import urlparse
import pandas as pd
import core

df = core.df

def nama_media(url):
    h = urlparse(str(url)).netloc.lower().split(':')[0]
    b = h.split('.')
    if len(b) < 2: return h or 'tidak diketahui'
    n = 3 if len(b) > 2 and b[-2] in ('co', 'or', 'go', 'ac', 'web', 'my') else 2
    return '.'.join(b[-n:])

df['sumber'] = df.url.map(nama_media)
core.PILIHAN['sumber'] = [core.SEMUA_PIL] + df.sumber.value_counts().index.tolist()

def tanggal_url(url):
    m = re.search(r'(?<!\d)(20[01]\d|202[0-6])[/-]?(0[1-9]|1[0-2])[/-]?(0[1-9]|[12]\d|3[01])', str(url))
    return '-'.join(m.groups()) if m else ''

FILE = f'{core.DIR}/tanggal.csv'
peta_tgl = {}
if os.path.exists(FILE):
    t = pd.read_csv(FILE, dtype=str).dropna()
    peta_tgl = dict(zip(t.url, t.tanggal))
df['tanggal'] = [peta_tgl.get(u) or tanggal_url(u) for u in df.url]
df['tahun'] = df.tanggal.str.extract(r'(20\d\d)', expand=False).fillna('Tidak diketahui')
core.PILIHAN['tahun'] = [core.SEMUA_PIL] + sorted(df.tahun.unique())
print('Berita bertanggal:', (df.tanggal != '').sum(), 'dari', len(df))

# ---- Perkiraan tanggal kejadian dari isi berita ----
from datetime import date, timedelta
BULAN = ['januari', 'februari', 'maret', 'april', 'mei', 'juni', 'juli', 'agustus', 'september', 'oktober', 'november', 'desember']
HARI = r'(?:senin|selasa|rabu|kamis|jumat|jum\'at|sabtu|minggu|ahad)'
POLA_TGL = re.compile(
    rf'\b(?:{HARI}\s*(?:pagi|siang|sore|malam)?\s*,?\s*)?\(?\b(\d{{1,2}})(?:/(\d{{1,2}})(?:/(\d{{4}}))?\b|\s+({"|".join(BULAN)})\b(?:\s+(20\d\d))?)', re.I)

def tanggal_kejadian(teks, terbit):
    try:
        acuan = date.fromisoformat(terbit[:10])
    except ValueError:
        acuan = None
    for m in POLA_TGL.finditer(teks[:1500]):
        h, b_angka, th1, b_nama, th2 = m.groups()
        # "12/3" tanpa nama hari atau tahun bisa berupa pecahan, jadi dilewati
        if b_angka and not th1 and not re.match(HARI, m.group(0), re.I): continue
        bulan = int(b_angka) if b_angka else BULAN.index(b_nama.lower()) + 1
        tahun = th1 or th2 or (acuan.year if acuan else None)
        if not tahun: continue
        try:
            d = date(int(tahun), bulan, int(h))
        except ValueError:
            continue
        if acuan and not (th1 or th2) and d > acuan + timedelta(days=1):
            d = d.replace(year=d.year - 1) if (bulan, int(h)) != (2, 29) else d
        if acuan and d > acuan + timedelta(days=1): continue   # agenda mendatang, bukan kejadian
        return f'{d.day} {BULAN[d.month - 1].title()} {d.year}'
    return 'tidak disebutkan dalam berita'

_rincian_asli = core.rincian
def _rincian(i):
    r = df[df.id == i].iloc[0]
    return _rincian_asli(i) | {'kejadian': tanggal_kejadian(r.teks, r.tanggal)}
core.rincian = _rincian
