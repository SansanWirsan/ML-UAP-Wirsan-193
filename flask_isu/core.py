import os, re, json, urllib.request
from collections import Counter
import numpy as np, pandas as pd, plotly.express as px
from transformers import pipeline
from model import df, DIR, LABELS, device, prediksi
WILAYAH = {
 'Aceh': 'Aceh|Lhokseumawe|Meulaboh', 'Sumatera Utara': 'Sumatera Utara|Sumut|Medan|Deli Serdang|Danau Toba|Binjai|Langkat',
 'Sumatera Barat': 'Sumatera Barat|Sumbar|Padang|Bukittinggi|Agam|Mentawai', 'Riau': 'Riau(?!\\s*Kepulauan)|Pekanbaru|Dumai|Pelalawan|Bengkalis|Indragiri|Rokan|Siak',
 'Kepulauan Riau': 'Kepulauan Riau|Kepri|Batam|Tanjungpinang|Bintan|Natuna', 'Jambi': 'Jambi|Muaro Jambi|Kerinci',
 'Sumatera Selatan': 'Sumatera Selatan|Sumsel|Palembang|Ogan Komering|Ogan Ilir|Musi Banyuasin', 'Bengkulu': 'Bengkulu',
 'Lampung': 'Lampung|Way Kambas', 'Kepulauan Bangka Belitung': 'Bangka Belitung|Babel|Pangkalpinang|Belitung',
 'DKI Jakarta': 'Jakarta|Kepulauan Seribu', 'Jawa Barat': 'Jawa Barat|Jabar|Bandung|Bogor|Bekasi|Depok|Karawang|Cirebon|Sukabumi|Tasikmalaya|Garut|Citarum|Purwakarta|Cimahi',
 'Jawa Tengah': 'Jawa Tengah|Jateng|Semarang|Surakarta|Solo|Pekalongan|Cilacap|Banyumas|Kudus|Magelang|Klaten|Boyolali|Tegal',
 'Daerah Istimewa Yogyakarta': 'Yogyakarta|Jogja|Sleman|Bantul|Gunungkidul|Kulon Progo',
 'Jawa Timur': 'Jawa Timur|Jatim|Surabaya|Malang|Sidoarjo|Gresik|Banyuwangi|Mojokerto|Kediri|Madiun|Jember|Lumajang|Probolinggo',
 'Banten': 'Banten|Tangerang|Cilegon|Pandeglang|Ujung Kulon', 'Bali': 'Bali|Denpasar|Badung|Gianyar|Buleleng',
 'Nusa Tenggara Barat': 'Nusa Tenggara Barat|NTB|Lombok|Mataram|Sumbawa|Bima', 'Nusa Tenggara Timur': 'Nusa Tenggara Timur|NTT|Kupang|Labuan Bajo|Manggarai|Pulau Komodo|Sumba|Flores',
 'Kalimantan Barat': 'Kalimantan Barat|Kalbar|Pontianak|Ketapang|Sintang|Kapuas Hulu', 'Kalimantan Tengah': 'Kalimantan Tengah|Kalteng|Palangka ?Raya|Kotawaringin|Pulang Pisau',
 'Kalimantan Selatan': 'Kalimantan Selatan|Kalsel|Banjarmasin|Banjarbaru|Tanah Bumbu', 'Kalimantan Timur': 'Kalimantan Timur|Kaltim|Samarinda|Balikpapan|Kutai|Bontang|Berau',
 'Kalimantan Utara': 'Kalimantan Utara|Kaltara|Tarakan|Nunukan', 'Sulawesi Utara': 'Sulawesi Utara|Sulut|Manado|Bitung', 'Gorontalo': 'Gorontalo',
 'Sulawesi Tengah': 'Sulawesi Tengah|Sulteng|Palu|Morowali|Poso|Donggala', 'Sulawesi Barat': 'Sulawesi Barat|Sulbar|Mamuju',
 'Sulawesi Selatan': 'Sulawesi Selatan|Sulsel|Makassar|Gowa|Maros|Luwu', 'Sulawesi Tenggara': 'Sulawesi Tenggara|Sultra|Kendari|Konawe|Wakatobi|Kolaka',
 'Maluku': 'Maluku(?! Utara)|Ambon', 'Maluku Utara': 'Maluku Utara|Malut|Ternate|Halmahera',
 'Papua': 'Papua(?! Barat| Tengah| Selatan| Pegunungan)|Jayapura', 'Papua Barat': 'Papua Barat(?! Daya)|Manokwari', 'Papua Barat Daya': 'Papua Barat Daya|Sorong|Raja Ampat',
 'Papua Tengah': 'Papua Tengah|Nabire|Mimika|Timika', 'Papua Selatan': 'Papua Selatan|Merauke', 'Papua Pegunungan': 'Papua Pegunungan|Wamena|Jayawijaya'}
POLA_WIL = {p: re.compile(r'\b(?:' + v + r')\b') for p, v in WILAYAH.items()}

def lokasi(t):
    awal = re.sub(r'(?i)\bjakarta\b(?=\s*[,(\-–—])', ' ', t[:400]); t = awal + t[400:]
    return '; '.join(p for p, r in POLA_WIL.items() if r.search(t))

KRISIS = r'korban jiwa|tewas|meninggal|darurat|evakuasi|mengungsi|jebol|beracun|terbakar|kebakaran|banjir|longsor|keracunan|krisis|parah|mengancam|bencana'
EDUKASI = r'kampanye|edukasi|sosialisasi|gerakan menanam|lomba|pelatihan|peringatan hari'
def urgensi(t):
    t = t.lower()
    s = len(set(re.findall(r'\b(?:' + KRISIS + r')\b', t))) - len(set(re.findall(r'\b(?:' + EDUKASI + r')\b', t)))
    return 'Kritis' if s >= 3 else 'Sedang' if s >= 1 else 'Rendah'

CACHE = f'{DIR}/dashboard_tambahan.csv'
if os.path.exists(CACHE):
    t = pd.read_csv(CACHE, keep_default_na=False)
else:
    t = pd.DataFrame({'id': df.id, 'provinsi': df.teks.map(lokasi), 'urgensi': df.teks.map(urgensi)}); t.to_csv(CACHE, index=False)
df = df.merge(t, on='id', how='left')
df['judul'] = df.teks.str.slice(0, 120)
print('Berita dengan lokasi:', (df.provinsi != '').sum(), 'dari', len(df))
print(df.urgensi.value_counts())
_ner = None
def ner(x):
    global _ner
    if _ner is None:
        import torch as _torch
        _orig_load = _torch.load
        def _legacy_torch_load(*args, **kwargs):
            kwargs['weights_only'] = False
            return _orig_load(*args, **kwargs)
        _torch.load = _legacy_torch_load
        try:
            _ner = pipeline('token-classification', model='cahya/bert-base-indonesian-NER', aggregation_strategy='first',
                            device=0 if device == 'cuda' else -1)
        finally:
            _torch.load = _orig_load
    return _ner(x)
STOP = set('yang dan di ke dari ini itu untuk dengan pada dalam akan juga tidak ada adalah sebagai oleh kata ujar karena bisa telah sudah atau para tersebut saat lebih'.split())

def kalimat(t): return [k.strip() for k in re.split(r'(?<=[.!?])\s+(?=[A-Z"])', t) if len(k.split()) > 6]

def ringkas(t, n=3):
    k = kalimat(t)
    if len(k) <= n: return ' '.join(k)
    frek = Counter(w for w in re.findall(r'\w+', t.lower()) if w not in STOP and len(w) > 2)
    skor = [sum(frek[w] for w in set(re.findall(r'\w+', s.lower()))) / len(s.split()) ** 0.5 * (1.3 if i == 0 else 1) for i, s in enumerate(k)]
    return ' '.join(k[i] for i in sorted(np.argsort(skor)[-n:]))

POLA_AKTOR = re.compile(
    r'\b(?:'
    r'(?:Kementerian|Dinas|Balai|Badan|Lembaga|Pemprov|Pemkab|Pemkot|Pemerintah\s+(?:Daerah|Provinsi|Kabupaten|Kota|Pusat)|'
    r'Polres|Polda|Polsek|Kejaksaan|Pengadilan|Komisi|Universitas|Institut|Yayasan|Komunitas|PT|CV)\s+'
    r'(?:[A-Z][A-Za-z0-9&.\-]*)(?:\s+[A-Z][A-Za-z0-9&.\-]*){0,3}'
    r'|KLHK|BMKG|BNPB|BPBD|DLH|Walhi|Greenpeace|WWF|BRGM|KPK|DPR|DPRD|WHO|PBB'
    r')\b'
)

def _ekstrak_aktor_ringan(teks):
    hasil = []
    for m in POLA_AKTOR.finditer(teks[:3500]):
        nama = m.group(0).strip(' .,')
        if len(nama) > 2 and nama not in hasil:
            hasil.append(nama)
    return hasil

def rincian(id_berita):
    r = df[df.id == id_berita].iloc[0]
    aktor = []
    if os.environ.get('SKIP_SANITY_CHECK') == '1':
        aktor = _ekstrak_aktor_ringan(r.teks)
    else:
        try:
            for k in kalimat(r.teks)[:25]:
                for e in ner(k[:1000]):
                    nama = k[e['start']:e['end']].strip(' .,')
                    if e['entity_group'] in ('ORG', 'NOR', 'PER') and len(nama) > 2 and nama not in aktor: aktor.append(nama)
        except Exception as exc:
            print(f'[warn] NER failed for id={id_berita}: {exc}', flush=True)
            aktor = _ekstrak_aktor_ringan(r.teks)
    dampak = re.findall(r'(?i)\b\d[\d.,]*\s*(?:(?:ribu|juta|miliar)\s*)?(?:hektare|hektar|ha|ton|orang|jiwa|korban|rumah|kepala keluarga|ekor|meter kubik)\b', r.teks)
    return dict(label=r.label, urgensi=r.urgensi, ringkasan=ringkas(r.teks), lokasi=r.provinsi or 'tidak terdeteksi',
                aktor=', '.join(aktor[:12]) or 'tidak terdeteksi', dampak=', '.join(dict.fromkeys(dampak)) or 'tidak disebutkan', url=r.url)

URL_PETA = 'https://raw.githubusercontent.com/denyherianto/indonesia-geojson-topojson-maps-with-38-provinces/main/GeoJSON/indonesia-38-provinces.geojson'
FILE_PETA = f'{DIR}/provinsi.geojson'
if not os.path.exists(FILE_PETA): urllib.request.urlretrieve(URL_PETA, FILE_PETA)
PETA = json.load(open(FILE_PETA, encoding='utf-8'))
for f in PETA['features']:
    g = f['geometry']
    daftar = [g['coordinates']] if g['type'] == 'Polygon' else g['coordinates']
    for poligon in daftar:
        for garis in poligon:
            garis.reverse()
SEMUA_PIL = 'Semua'
PILIHAN = {'kategori': [SEMUA_PIL] + LABELS, 'sumber': [SEMUA_PIL] + df.sumber.value_counts().index.tolist(),
           'provinsi': [SEMUA_PIL] + list(WILAYAH), 'urgensi': [SEMUA_PIL, 'Kritis', 'Sedang', 'Rendah']}

def saring(kat, sumber, prov, urg, cari=''):
    x = df
    if kat != SEMUA_PIL: x = x[x.label == kat]
    if sumber != SEMUA_PIL: x = x[x.sumber == sumber]
    if prov != SEMUA_PIL: x = x[x.provinsi.str.split('; ').map(lambda l: prov in l)]
    if urg != SEMUA_PIL: x = x[x.urgensi == urg]
    cari = (cari or '').strip()
    if cari:
        # Mendukung pencarian multi-kata (setiap kata harus muncul dalam teks, tidak sensitif huruf besar/kecil)
        kata_list = [k for k in cari.split() if k]
        for k in kata_list:
            x = x[x.teks.str.contains(k, case=False, regex=False, na=False)]
    return x
