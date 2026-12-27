import json, os, re
from collections import Counter
import pandas as pd, torch
from torch import nn
from sklearn.model_selection import train_test_split
from transformers import AutoConfig, AutoTokenizer, AutoModelForSequenceClassification

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'[startup] Loading dataset from {DIR}/berita_berlabel.csv ...', flush=True)
df = pd.read_csv(f'{DIR}/berita_berlabel.csv')
print(f'[startup] Dataset loaded: {len(df)} rows', flush=True)
KATA = {
 'Pencemaran Lingkungan': r'pencemaran(?! nama baik)|polusi|polutan|tercemar|mencemari|kualitas udara|uji emisi|kerusakan lingkungan',
 'Sampah dan Limbah': r'sampah(?! masyarakat)|limbah|daur ulang',
 'Perubahan Iklim': r'perubahan iklim|krisis iklim|pemanasan global|emisi karbon|gas rumah kaca|emisi gas',
 'Kerusakan Hutan': r'deforestasi|penggundulan hutan|pembalakan liar|perambahan|kebakaran hutan|karhutla|kabut asap|tambang ilegal|penambangan ilegal',
 'Konservasi Alam': r'konservasi|satwa|mangrove|terumbu karang|reboisasi|penghijauan|cagar alam|taman nasional|orangutan|harimau sumatera|keanekaragaman hayati|hutan lindung|perburuan liar|hewan langka',
}
LABELS = list(KATA)
POLA = {k: re.compile(r'\b(?:' + v + r')(?:nya)?\b') for k, v in KATA.items()}
SEMUA = re.compile(r'\b(?:' + '|'.join(KATA.values()) + r')(?:nya)?\b')

def beri_label(teks):
    t = teks.lower(); skor = {}
    for k, p in POLA.items():
        pos = [m.start() for m in p.finditer(t)]
        if pos: skor[k] = (len(pos) + 3 * sum(i < 200 for i in pos), -pos[0])
    return max(skor, key=skor.get) if skor else None
VOCAB_CACHE = f'{DIR}/vocab.json'
if os.environ.get('SKIP_SANITY_CHECK') == '1' and os.path.exists(VOCAB_CACHE):
    with open(VOCAB_CACHE, encoding='utf-8') as _vf:
        vocab = json.load(_vf)
    test = None
else:
    # Kosakata BiLSTM dibangun ulang persis seperti saat training
    d = df.drop_duplicates('teks').copy()
    d['input'] = d.teks.str.lower().apply(lambda t: re.sub(r'\s+', ' ', SEMUA.sub(' ', t)).strip())
    d['y'] = d.label.map({k: i for i, k in enumerate(LABELS)})
    d = d.drop_duplicates('input')
    train, sisa = train_test_split(d, test_size=0.30, stratify=d.y, random_state=42)
    _, test = train_test_split(sisa, test_size=0.50, stratify=sisa.y, random_state=42)
    vocab = {w: i + 2 for i, (w, _) in enumerate(Counter(w for t in train.input for w in t.split()[:300]).most_common(40000))}

class BiLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(len(vocab) + 2, 128, padding_idx=0)
        self.lstm = nn.LSTM(128, 128, batch_first=True, bidirectional=True)
        self.drop, self.fc = nn.Dropout(0.4), nn.Linear(256, 5)
    def forward(self, ids):
        h, _ = self.lstm(self.emb(ids))
        h = h.masked_fill((ids == 0).unsqueeze(-1), -1e4)
        return self.fc(self.drop(h.max(1).values))

print(f'[startup] Vocab built: {len(vocab)} tokens. Loading BiLSTM...', flush=True)
lstm = BiLSTM(); lstm.load_state_dict(torch.load(f'{DIR}/BiLSTM.pt', map_location=device)); lstm.to(device).eval()
print('[startup] BiLSTM ready!', flush=True)

NAMA = 'indobenchmark/indobert-base-p1'
META_DIR = f'{DIR}/indobert_meta'
tok = None
bert = None

def _load_bert():
    global tok, bert
    if tok is not None and bert is not None:
        return tok, bert
    import gc
    if os.path.isdir(META_DIR) and os.path.exists(f'{META_DIR}/config.json'):
        print(f'[startup] Loading IndoBERT tokenizer & config from local {META_DIR}', flush=True)
        tok = AutoTokenizer.from_pretrained(META_DIR, local_files_only=True)
        cfg = AutoConfig.from_pretrained(META_DIR, num_labels=5, local_files_only=True)
    else:
        tok = AutoTokenizer.from_pretrained(NAMA)
        cfg = AutoConfig.from_pretrained(NAMA, num_labels=5)
    # Alokasikan kerangka di meta device (0 byte RAM) agar aman dari OOM di cloud
    with torch.device('meta'):
        bert = AutoModelForSequenceClassification.from_config(cfg)
    print('[startup] Loading IndoBERT.pt weights (mmap)...', flush=True)
    state = torch.load(f'{DIR}/IndoBERT.pt', map_location=device, mmap=True, weights_only=True)
    bert.load_state_dict(state, assign=True)
    # Materialisasi non-persistent buffers yang tertinggal di meta device (penyebab nan% sebelumnya)
    for buf_name, buf in list(bert.named_buffers()):
        if not buf.is_meta:
            continue
        parts = buf_name.split('.')
        mod = bert
        for p in parts[:-1]:
            mod = getattr(mod, p)
        if parts[-1] == 'position_ids':
            mod.register_buffer(
                'position_ids',
                torch.arange(cfg.max_position_embeddings, dtype=torch.long, device=device).expand((1, -1)),
                persistent=False,
            )
        elif parts[-1] == 'token_type_ids':
            mod.register_buffer(
                'token_type_ids',
                torch.zeros((1, cfg.max_position_embeddings), dtype=torch.long, device=device),
                persistent=False,
            )
        else:
            mod.register_buffer(
                parts[-1],
                torch.zeros(buf.shape, dtype=buf.dtype, device=device),
                persistent=False,
            )
    del state
    gc.collect()
    bert.eval()
    print('[startup] IndoBERT ready!', flush=True)
    return tok, bert

if os.environ.get('SKIP_SANITY_CHECK') != '1':
    _load_bert()

def ke_ids(t): return [vocab.get(w, 1) for w in t.split()[:300]] or [1]

# Pemeriksaan: akurasi BiLSTM harus sekitar 0.912 (dapat dilewati saat deploy via SKIP_SANITY_CHECK=1)
if os.environ.get('SKIP_SANITY_CHECK') != '1' and test is not None:
    benar = 0
    with torch.no_grad():
        for i in range(0, len(test), 128):
            b = test.iloc[i:i+128]
            ids = nn.utils.rnn.pad_sequence([torch.tensor(ke_ids(t)) for t in b.input], batch_first=True).to(device)
            benar += (lstm(ids).argmax(1).cpu().numpy() == b.y.values).sum()
    print('Akurasi BiLSTM pada data uji:', round(benar / len(test), 4))
    assert benar / len(test) > 0.90, 'Kosakata tidak cocok dengan BiLSTM.pt, kirim output ini.'

@torch.no_grad()
def prediksi(teks):
    bersih = re.sub(r'\s+', ' ', SEMUA.sub(' ', (teks or '').lower())).strip()
    if len(bersih.split()) < 20: return {'Teks terlalu pendek': 1.0}, {'Teks terlalu pendek': 1.0}
    a = lstm(torch.tensor([ke_ids(bersih)]).to(device)).softmax(1)[0]
    _tok, _bert = _load_bert()
    enc = _tok(bersih, truncation=True, max_length=192, return_tensors='pt').to(device)
    b = _bert(**enc).logits.softmax(1)[0]
    return dict(zip(LABELS, a.tolist())), dict(zip(LABELS, b.tolist()))
