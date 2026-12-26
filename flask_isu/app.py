import io
import math
import re
import pandas as pd, plotly.express as px, plotly.graph_objects as go
from flask import Flask, render_template, request, jsonify, send_file, send_from_directory, Response
from markupsafe import escape, Markup
from plotly.offline import get_plotlyjs
import core
import tambahan
from core import df, DIR, SEMUA_PIL

app = Flask(__name__)
PLOTLY = get_plotlyjs()

FONT_UI = "'Plus Jakarta Sans', system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"

WARNA_KATEGORI = {
    'Pencemaran Lingkungan': '#4f46e5',
    'Sampah dan Limbah': '#f5b700',
    'Perubahan Iklim': '#e5484d',
    'Kerusakan Hutan': '#7c3aed',
    'Konservasi Alam': '#16b877',
}
WARNA_URGENSI = {
    'Kritis': '#e5484d',
    'Sedang': '#f5b700',
    'Rendah': '#16b877',
}

def hitung_gauge_svg(persen):
    pct = max(0.0, min(100.0, float(persen)))
    cx, cy, r = 150.0, 148.0, 112.0
    ang = math.pi * (1.0 - pct / 100.0)
    ex = cx + r * math.cos(ang)
    ey = cy - r * math.sin(ang)
    # Needle line extending slightly beyond both inner and outer edges of the thick arc
    nx1 = cx + (r - 24.0) * math.cos(ang)
    ny1 = cy - (r - 24.0) * math.sin(ang)
    nx2 = cx + (r + 24.0) * math.cos(ang)
    ny2 = cy - (r + 24.0) * math.sin(ang)
    return {
        'track_d': f'M {cx - r:.1f},{cy:.1f} A {r:.1f},{r:.1f} 0 0 1 {cx + r:.1f},{cy:.1f}',
        'val_d': f'M {cx - r:.1f},{cy:.1f} A {r:.1f},{r:.1f} 0 0 1 {ex:.2f},{ey:.2f}',
        'nx1': round(nx1, 2), 'ny1': round(ny1, 2),
        'nx2': round(nx2, 2), 'ny2': round(ny2, 2),
        'persen': round(pct, 1),
    }

def rapikan_grafik(fig, tinggi=360, legend_atas=False):
    fig.update_layout(
        template='plotly_white',
        height=tinggi,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family=FONT_UI, color='#16192c', size=12),
        margin=dict(l=44, r=20, t=42 if legend_atas else 20, b=46),
        hoverlabel=dict(bgcolor='#16192c', font_size=12, font_color='#fff', bordercolor='#4f46e5'),
    )
    if legend_atas:
        fig.update_layout(legend=dict(
            orientation='h',
            yanchor='bottom', y=1.03,
            xanchor='right', x=1.0,
            title_text='',
            bgcolor='rgba(255,255,255,0)',
            font=dict(size=12, color='#5a607f'),
        ))
    fig.update_xaxes(showgrid=False, linecolor='#e5e9f2', tickfont=dict(color='#5a607f', size=11.5))
    fig.update_yaxes(gridcolor='#eef1f7', griddash='dot', zerolinecolor='#e5e9f2', tickfont=dict(color='#8b90aa', size=11.5))
    return fig

def ambil():
    a = request.args
    return [a.get(k, SEMUA_PIL) for k in ('kategori', 'sumber', 'provinsi', 'urgensi')] + [a.get('cari', '').strip()]

def per_tahun(x):
    t = request.args.get('tahun', SEMUA_PIL)
    return x if t == SEMUA_PIL else x[x.tahun == t]

@app.route('/plotly.js')
def plotlyjs(): return Response(PLOTLY, mimetype='text/javascript')

def bangun_mini_peta_svg():
    W, H = 420.0, 165.0
    LON_MIN, LON_MAX = 95.0, 141.2
    LAT_MIN, LAT_MAX = -11.2, 6.2
    paths = []
    for feat in core.PETA['features']:
        geom = feat['geometry']
        polys = [geom['coordinates']] if geom['type'] == 'Polygon' else geom['coordinates']
        for poly in polys:
            for ring in poly:
                if len(ring) < 3:
                    continue
                pts = [
                    (
                        (p[0] - LON_MIN) / (LON_MAX - LON_MIN) * W,
                        (LAT_MAX - p[1]) / (LAT_MAX - LAT_MIN) * H,
                    )
                    for p in ring
                ]
                d_cmds = [f'M{pts[0][0]:.1f},{pts[0][1]:.1f}']
                px0, py0 = pts[0]
                for x, y in pts[1:]:
                    if abs(x - px0) >= 1.6 or abs(y - py0) >= 1.6:
                        d_cmds.append(f'L{x:.1f},{y:.1f}')
                        px0, py0 = x, y
                d_cmds.append('Z')
                paths.append(''.join(d_cmds))
    # Radar pin coordinates for major islands (lon, lat)
    pins = []
    for lon, lat, delay in [(106.85, -6.2, 0.0), (109.3, 0.0, 0.5), (119.4, -5.1, 1.0), (98.7, 3.6, 1.4), (138.0, -4.0, 0.8)]:
        pins.append({
            'x': round((lon - LON_MIN) / (LON_MAX - LON_MIN) * W, 1),
            'y': round((LAT_MAX - lat) / (LAT_MAX - LAT_MIN) * H, 1),
            'delay': delay,
        })
    return {'d': ' '.join(paths), 'pins': pins, 'w': int(W), 'h': int(H)}

@app.route('/')
def ringkasan():
    jml = df.label.value_counts().rename_axis('Kategori').reset_index(name='Berita')
    total = len(df)
    donut_items = [
        {
            'nama': r['Kategori'],
            'jumlah': int(r['Berita']),
            'persen': round(int(r['Berita']) / total * 100, 1) if total else 0,
            'warna': WARNA_KATEGORI.get(r['Kategori'], '#4f46e5'),
        }
        for _, r in jml.iterrows()
    ]

    # SanLab-style crisp Donut chart (thick white slice gaps)
    g1 = go.Figure(go.Pie(
        labels=jml['Kategori'],
        values=jml['Berita'],
        hole=0.68,
        sort=False,
        marker=dict(
            colors=[WARNA_KATEGORI.get(k, '#4f46e5') for k in jml['Kategori']],
            line=dict(color='#ffffff', width=4.5),
        ),
        textinfo='none',
        hovertemplate='<b>%{label}</b><br>%{value:,} berita (<b>%{percent}</b>)<extra></extra>',
    ))
    g1.update_layout(
        height=245,
        margin=dict(l=16, r=16, t=12, b=12),
        showlegend=False,
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(family=FONT_UI, color='#16192c'),
        annotations=[dict(
            text=f'<b>{total:,}</b><br><span style="font-size:11px;color:#8b90aa;">berita</span>',
            x=0.5, y=0.5, showarrow=False, font=dict(size=18, color='#16192c'),
        )],
        hoverlabel=dict(bgcolor='#16192c', font_size=12, font_color='#fff', bordercolor='#4f46e5'),
    )

    # SanLab-style rounded grouped bar chart (Urgensi per Kategori)
    urg_order = ['Kritis', 'Sedang', 'Rendah']
    kat_order = jml['Kategori'].tolist()
    g2 = go.Figure()
    for urg in urg_order:
        sub = df[df.urgensi == urg].label.value_counts()
        y_vals = [int(sub.get(k, 0)) for k in kat_order]
        g2.add_trace(go.Bar(
            name=urg,
            x=[k.replace(' ', '<br>', 1) for k in kat_order],
            y=y_vals,
            marker=dict(color=WARNA_URGENSI[urg], cornerradius=9, line=dict(width=0)),
            hovertemplate=f'<b>%{{x}}</b><br>{urg}: <b>%{{y:,}}</b> berita<extra></extra>',
        ))
    rapikan_grafik(g2, tinggi=320, legend_atas=True)
    g2.update_layout(
        barmode='group',
        bargap=0.28,
        bargroupgap=0.14,
        margin=dict(l=44, r=16, t=42, b=52),
    )
    g2.update_xaxes(tickangle=0, tickfont=dict(size=11, color='#5a607f'))
    g2.update_yaxes(title_text='')

    tren_df = df[df.tahun != 'Tidak diketahui']
    tren = tren_df.groupby(['tahun', 'label']).size().reset_index(name='Berita')
    g3 = px.line(tren, x='tahun', y='Berita', color='label', markers=True,
                 color_discrete_map=WARNA_KATEGORI, line_shape='spline',
                 labels={'tahun': 'Tahun', 'Berita': 'Jumlah Berita', 'label': 'Kategori Isu'})
    g3.update_traces(line=dict(width=2.8), marker=dict(size=6.5, line=dict(width=1.5, color='#ffffff')))
    rapikan_grafik(g3, tinggi=295, legend_atas=True)
    g3.update_layout(margin=dict(l=44, r=16, t=48, b=36))

    berlokasi = int((df.provinsi != '').sum())
    kritis = int((df.urgensi == 'Kritis').sum())
    persen_lokasi = round(berlokasi / total * 100, 1) if total else 0
    persen_kritis = round(kritis / total * 100, 1) if total else 0
    gauge_svg = hitung_gauge_svg(persen_lokasi)

    tahun_valid = sorted([t for t in df.tahun.unique() if t != 'Tidak diketahui'])
    rentang_tahun = f"{tahun_valid[0]}–{tahun_valid[-1]}" if len(tahun_valid) >= 2 else (tahun_valid[0] if tahun_valid else 'N/A')
    kat_teratas = jml.iloc[0] if len(jml) else None
    insight = {
        'kategori_teratas': kat_teratas['Kategori'] if kat_teratas is not None else '-',
        'jumlah_teratas': int(kat_teratas['Berita']) if kat_teratas is not None else 0,
        'persen_teratas': round(int(kat_teratas['Berita']) / total * 100, 1) if (kat_teratas is not None and total) else 0,
        'berlokasi': berlokasi,
        'belum_berlokasi': total - berlokasi,
        'persen_lokasi': persen_lokasi,
        'kritis': kritis,
        'non_kritis': total - kritis,
        'persen_kritis': persen_kritis,
        'rentang_tahun': rentang_tahun,
        'jumlah_bertanggal': len(tren_df),
    }
    # Filter tahun dengan volume bermakna agar grafik tren fokus dan tidak didominasi garis datar 0
    total_per_tahun = tren.groupby('tahun')['Berita'].sum()
    tahun_aktif = sorted(total_per_tahun[total_per_tahun >= 20].index.tolist())
    if not tahun_aktif:
        tahun_aktif = sorted(tren['tahun'].unique().tolist())

    chart_ringkasan = {
        'donut': {
            'labels': jml['Kategori'].tolist(),
            'values': [int(v) for v in jml['Berita'].tolist()],
            'colors': [WARNA_KATEGORI.get(k, '#4f46e5') for k in jml['Kategori'].tolist()],
        },
        'urgensi': {
            'labels': kat_order,
            'datasets': [
                {
                    'label': urg,
                    'data': [int(df[df.urgensi == urg].label.value_counts().get(k, 0)) for k in kat_order],
                    'backgroundColor': WARNA_URGENSI[urg],
                    'borderRadius': 8,
                    'borderSkipped': 'bottom',
                }
                for urg in urg_order
            ],
        },
        'tren': {
            'labels': tahun_aktif,
            'datasets': [
                {
                    'label': k,
                    'data': [
                        int(tren[(tren.tahun == th) & (tren.label == k)]['Berita'].sum())
                        for th in tahun_aktif
                    ],
                    'borderColor': WARNA_KATEGORI.get(k, '#4f46e5'),
                    'backgroundColor': WARNA_KATEGORI.get(k, '#4f46e5'),
                    'tension': 0.36,
                    'fill': False,
                    'pointRadius': 3.5,
                    'pointHoverRadius': 6,
                    'pointBackgroundColor': WARNA_KATEGORI.get(k, '#4f46e5'),
                    'pointBorderColor': '#ffffff',
                    'pointBorderWidth': 1.5,
                    'borderWidth': 2.5,
                }
                for k in kat_order
            ],
        },
    }

    return render_template('ringkasan.html', total=total, sumber=df.sumber.nunique(),
                           kategori_count=df.label.nunique(), insight=insight,
                           donut_items=donut_items, gauge_svg=gauge_svg,
                           mini_peta=bangun_mini_peta_svg(),
                           chart_ringkasan=chart_ringkasan,
                           grafik=[])

UKURAN = {'jumlah': 'Jumlah berita', 'kritis': '% berita Kritis', 'indeks': 'Indeks keparahan (0-100)'}
MIN_BERITA = 30

def _warna_gradasi(nilai, vmin, vmax, stops):
    if vmax <= vmin:
        t = 0.5
    else:
        t = max(0.0, min(1.0, (nilai - vmin) / (vmax - vmin)))
    for i in range(len(stops) - 1):
        p0, c0 = stops[i]
        p1, c1 = stops[i + 1]
        if t <= p1:
            f = 0.0 if p1 == p0 else (t - p0) / (p1 - p0)
            r0, g0, b0 = int(c0[1:3], 16), int(c0[3:5], 16), int(c0[5:7], 16)
            r1, g1, b1 = int(c1[1:3], 16), int(c1[3:5], 16), int(c1[5:7], 16)
            return f'#{int(r0 + (r1 - r0) * f):02x}{int(g0 + (g1 - g0) * f):02x}{int(b0 + (b1 - b0) * f):02x}'
    return stops[-1][1]

def bangun_peta_svg(t_df, ukuran, minimum):
    W, H = 1000.0, 392.0
    PAD_X, PAD_TOP, PAD_BOT = 18.0, 18.0, 34.0
    LON_MIN, LON_MAX = 95.1, 141.15
    LAT_MIN, LAT_MAX = -11.0, 6.0

    def proj(lon, lat):
        x = PAD_X + (lon - LON_MIN) / (LON_MAX - LON_MIN) * (W - 2 * PAD_X)
        y = PAD_TOP + (LAT_MAX - lat) / (LAT_MAX - LAT_MIN) * (H - PAD_TOP - PAD_BOT)
        return x, y

    palet = {
        'jumlah': [(0.0, '#7dd3fc'), (0.32, '#38bdf8'), (0.62, '#0ea5e9'), (0.85, '#2563eb'), (1.0, '#1d4ed8')],
        'kritis': [(0.0, '#7dd3fc'), (0.35, '#38bdf8'), (0.65, '#f59e0b'), (0.88, '#f97316'), (1.0, '#ea580c')],
        'indeks': [(0.0, '#93c5fd'), (0.35, '#38bdf8'), (0.68, '#06b6d4'), (0.88, '#4f46e5'), (1.0, '#3730a3')],
    }
    stops = palet[ukuran]

    data_map = {}
    for _, row in t_df.iterrows():
        val = row[ukuran]
        is_valid = pd.notna(val)
        data_map[row['Provinsi']] = {
            'jumlah': int(row['jumlah']),
            'kritis': None if pd.isna(row['kritis']) else float(row['kritis']),
            'indeks': None if pd.isna(row['indeks']) else float(row['indeks']),
            'val': float(val) if is_valid else None,
            'valid': is_valid,
        }

    vals = [d['val'] for d in data_map.values() if d['valid']]
    vmin = min(vals) if vals else 0.0
    vmax = max(vals) if vals else 1.0

    ada_urut = sorted(
        [(p, d) for p, d in data_map.items() if d['valid']],
        key=lambda item: item[1]['val'],
        reverse=True,
    )
    top1_nama = ada_urut[0][0] if ada_urut else None
    top2_list = ada_urut[:2]

    # Precompute SVG path & centroid for each province feature
    prov_shapes = []
    centroids = {}
    for feat in core.PETA['features']:
        nama = feat['properties'].get('PROVINSI', '')
        geom = feat['geometry']
        polys = [geom['coordinates']] if geom['type'] == 'Polygon' else geom['coordinates']

        parts = []
        best_area, best_cx, best_cy = -1.0, 0.0, 0.0
        for poly in polys:
            for ring in poly:
                if len(ring) < 3:
                    continue
                pts = [proj(p[0], p[1]) for p in ring]
                # Simplify tiny consecutive duplicates for lighter SVG
                d_cmds = [f'M{pts[0][0]:.1f},{pts[0][1]:.1f}']
                prev_x, prev_y = pts[0]
                for px_v, py_v in pts[1:]:
                    if abs(px_v - prev_x) >= 0.45 or abs(py_v - prev_y) >= 0.45:
                        d_cmds.append(f'L{px_v:.1f},{py_v:.1f}')
                        prev_x, prev_y = px_v, py_v
                d_cmds.append('Z')
                parts.append(''.join(d_cmds))

                # Shoelace area/centroid to pick main island per province
                area2 = 0.0
                cx_s, cy_s = 0.0, 0.0
                for i in range(len(pts) - 1):
                    x0, y0 = pts[i]
                    x1, y1 = pts[i + 1]
                    cross = x0 * y1 - x1 * y0
                    area2 += cross
                    cx_s += (x0 + x1) * cross
                    cy_s += (y0 + y1) * cross
                if abs(area2) > best_area and abs(area2) > 1e-4:
                    best_area = abs(area2)
                    best_cx = cx_s / (3.0 * area2)
                    best_cy = cy_s / (3.0 * area2)

        if not parts:
            continue
        centroids[nama] = (best_cx, best_cy)
        info = data_map.get(nama, {'jumlah': 0, 'kritis': None, 'indeks': None, 'val': None, 'valid': False})
        if info['valid']:
            if nama == top1_nama and ukuran == 'jumlah':
                fill = '#2be4c3'   # highlighted aqua-mint like reference top region
            else:
                fill = _warna_gradasi(info['val'], vmin, vmax, stops)
        else:
            fill = '#cfe6fa'

        cx_val, cy_val = centroids[nama]
        prov_shapes.append({
            'nama': nama,
            'd': ' '.join(parts),
            'fill': fill,
            'valid': info['valid'],
            'is_top': nama == top1_nama,
            'cx_pct': round(cx_val / W * 100, 2),
            'cy_pct': round(cy_val / H * 100, 2),
            'jumlah': info['jumlah'],
            'kritis': '-' if info['kritis'] is None else f"{info['kritis']:.1f}%",
            'indeks': '-' if info['indeks'] is None else f"{info['indeks']:.1f}",
            'val_short': (
                f"{int(info['val']):,}" if (info['valid'] and ukuran == 'jumlah')
                else (f"{info['val']:.1f}%" if (info['valid'] and ukuran == 'kritis')
                else (f"{info['val']:.1f}" if info['valid'] else '-'))
            ),
            'val_label': (
                f"{int(info['val']):,} berita" if (info['valid'] and ukuran == 'jumlah')
                else (f"{info['val']:.1f}%" if (info['valid'] and ukuran == 'kritis')
                else (f"{info['val']:.1f} / 100" if info['valid'] else (f"Sampel < {minimum}" if ukuran != 'jumlah' else 'Tidak ada data')))
            ),
        })

    # Pemetaan wilayah pulau besar agar kartu sorotan tersebar merata dari barat ke timur
    REGION_MAP = {
        'Aceh': 'Sumatera', 'Sumatera Utara': 'Sumatera', 'Sumatera Barat': 'Sumatera',
        'Riau': 'Sumatera', 'Kepulauan Riau': 'Sumatera', 'Jambi': 'Sumatera',
        'Sumatera Selatan': 'Sumatera', 'Bengkulu': 'Sumatera', 'Lampung': 'Sumatera',
        'Kepulauan Bangka Belitung': 'Sumatera',
        'DKI Jakarta': 'Jawa', 'Jawa Barat': 'Jawa', 'Jawa Tengah': 'Jawa',
        'Daerah Istimewa Yogyakarta': 'Jawa', 'Jawa Timur': 'Jawa', 'Banten': 'Jawa',
        'Kalimantan Barat': 'Kalimantan', 'Kalimantan Tengah': 'Kalimantan',
        'Kalimantan Selatan': 'Kalimantan', 'Kalimantan Timur': 'Kalimantan',
        'Kalimantan Utara': 'Kalimantan',
        'Sulawesi Utara': 'Sulawesi', 'Gorontalo': 'Sulawesi', 'Sulawesi Tengah': 'Sulawesi',
        'Sulawesi Barat': 'Sulawesi', 'Sulawesi Selatan': 'Sulawesi', 'Sulawesi Tenggara': 'Sulawesi',
        'Bali': 'Bali & Nusa Tenggara', 'Nusa Tenggara Barat': 'Bali & Nusa Tenggara',
        'Nusa Tenggara Timur': 'Bali & Nusa Tenggara',
        'Maluku': 'Maluku & Papua', 'Maluku Utara': 'Maluku & Papua',
        'Papua': 'Maluku & Papua', 'Papua Barat': 'Maluku & Papua',
        'Papua Barat Daya': 'Maluku & Papua', 'Papua Tengah': 'Maluku & Papua',
        'Papua Selatan': 'Maluku & Papua', 'Papua Pegunungan': 'Maluku & Papua',
    }
    REGION_ORDER = ['Sumatera', 'Jawa', 'Kalimantan', 'Sulawesi', 'Bali & Nusa Tenggara', 'Maluku & Papua']
    REGION_TONE = {
        'Sumatera': 'sky',
        'Jawa': 'blue',
        'Kalimantan': 'teal',
        'Sulawesi': 'indigo',
        'Bali & Nusa Tenggara': 'orange',
        'Maluku & Papua': 'violet',
    }

    # Pilih Top 1 provinsi valid dari masing-masing pulau besar
    callouts = []
    for reg in REGION_ORDER:
        kandidat = [(p, d) for p, d in ada_urut if REGION_MAP.get(p) == reg and p in centroids]
        if not kandidat:
            continue
        nama, info = kandidat[0]
        cx, cy = centroids[nama]
        left_pct = round(cx / W * 100, 2)
        top_pct = round(cy / H * 100, 2)
        val_txt = (
            f"{int(info['val']):,}" if ukuran == 'jumlah'
            else (f"{info['val']:.1f}%" if ukuran == 'kritis' else f"{info['val']:.1f}")
        )
        # Posisi kartu pintar agar tersebar rapi dan tidak saling menutupi pulau
        if reg == 'Sumatera':
            shift_x, shift_y = -62, -56
        elif reg == 'Jawa':
            shift_x, shift_y = -60, -56
        elif reg == 'Kalimantan':
            shift_x, shift_y = -58, -62
        elif reg == 'Sulawesi':
            shift_x, shift_y = -52, -62
        elif reg == 'Bali & Nusa Tenggara':
            shift_x, shift_y = -56, 14
        else:  # Maluku & Papua
            shift_x, shift_y = -112, -58
        if left_pct < 12:
            shift_x = 12
        elif left_pct > 86:
            shift_x = -132

        callouts.append({
            'is_overall_top': nama == top1_nama,
            'region': reg,
            'nama': nama,
            'val_txt': val_txt,
            'left_pct': left_pct,
            'top_pct': top_pct,
            'shift_x': shift_x,
            'shift_y': shift_y,
            'tone': 'blue' if nama == top1_nama else REGION_TONE.get(reg, 'sky'),
        })

    grad_css = ', '.join(f'{c} {int(p * 100)}%' for p, c in stops)
    vmin_txt = f'{int(vmin):,}' if ukuran == 'jumlah' else f"{vmin:.1f}{'%' if ukuran == 'kritis' else ''}"
    vmax_txt = f'{int(vmax):,}' if ukuran == 'jumlah' else f"{vmax:.1f}{'%' if ukuran == 'kritis' else ''}"
    return {
        'width': int(W),
        'height': int(H),
        'shapes': prov_shapes,
        'callouts': callouts,
        'grad_css': grad_css,
        'vmin_txt': vmin_txt,
        'vmax_txt': vmax_txt,
    }

@app.route('/peta')
def peta():
    kat, urg = request.args.get('kategori', SEMUA_PIL), request.args.get('urgensi', SEMUA_PIL)
    persen = request.args.get('persen', '1') == '1'
    ukuran = request.args.get('ukuran', 'indeks')
    if ukuran not in UKURAN: ukuran = 'indeks'
    # Ukuran keparahan memakai semua tingkat urgensi, jadi filter urgensi hanya untuk jumlah berita
    x = core.saring(kat, SEMUA_PIL, SEMUA_PIL, urg if ukuran == 'jumlah' else SEMUA_PIL)
    x = per_tahun(x)
    e = x.assign(p=x.provinsi.str.split('; '), kritis=(x.urgensi == 'Kritis') * 100.0,
                 indeks=x.urgensi.map({'Rendah': 0, 'Sedang': 50, 'Kritis': 100})).explode('p')
    g = e.groupby('p').agg(jumlah=('id', 'size'), kritis=('kritis', 'mean'), indeks=('indeks', 'mean'))
    t = g.reindex(list(core.WILAYAH)).rename_axis('Provinsi').reset_index()
    t['jumlah'] = t.jumlah.fillna(0).astype(int)
    if ukuran != 'jumlah':
        t.loc[t.jumlah < MIN_BERITA, ['kritis', 'indeks']] = None   # sampel terlalu kecil
    t[['kritis', 'indeks']] = t[['kritis', 'indeks']].round(1)
    ada = t.dropna(subset=[ukuran]).copy()
    kosong = t[t[ukuran].isna()].copy()

    peta_svg = bangun_peta_svg(t, ukuran, MIN_BERITA)

    peta_stats = {
        'tertinggi_prov': ada.sort_values(ukuran, ascending=False).iloc[0]['Provinsi'] if not ada.empty else '-',
        'tertinggi_val': (
            f"{int(ada[ukuran].max()):,}" if (not ada.empty and ukuran == 'jumlah')
            else (f"{ada[ukuran].max():.1f}{'%' if ukuran == 'kritis' else ''}" if not ada.empty else '-')
        ),
        'rata_rata': (
            f"{ada[ukuran].mean():.1f}{'%' if ukuran == 'kritis' else ''}" if not ada.empty else '-'
        ),
        'disamarkan': int(len(kosong)),
        'aktif': int(len(ada)),
    }

    m = df[df.sumber.isin(df.sumber.value_counts().head(15).index)]
    tab = pd.crosstab(m.sumber, m.label, normalize='index' if persen else False)
    z_vals = (tab * 100 if persen else tab).round(1)
    max_z = float(z_vals.values.max()) if z_vals.size else 1.0
    hm_cols = [
        {'full': c, 'short': c.replace(' Lingkungan', '').replace(' dan Limbah', '').replace('Perubahan ', '').replace('Kerusakan ', '').replace(' Alam', '')}
        for c in z_vals.columns
    ]
    hm_rows = []
    for media_name, row in z_vals.iterrows():
        cells = []
        row_max = float(row.max()) if len(row) else 1.0
        for col_name, val in row.items():
            v = float(val)
            ratio = (v / max_z) if max_z > 0 else 0.0
            is_row_top = (v == row_max and v > 0)
            if ratio >= 0.72:
                cls = 'hm-hi'
            elif ratio >= 0.48:
                cls = 'hm-mid-hi'
            elif ratio >= 0.28:
                cls = 'hm-mid'
            else:
                cls = 'hm-low'
            cells.append({
                'col': col_name,
                'val': v,
                'txt': f'{v:.1f}%' if persen else f'{int(v):,}',
                'cls': cls,
                'is_top': is_row_top,
            })
        hm_rows.append({'media': media_name, 'cells': cells})
    heatmap_media = {'cols': hm_cols, 'rows': hm_rows, 'persen': persen, 'media_count': len(hm_rows)}

    return render_template('peta.html', pil=core.PILIHAN, kat=kat, urg=urg, thn=request.args.get('tahun', SEMUA_PIL), persen=persen,
                           ukuran=ukuran, daftar=UKURAN, minimum=MIN_BERITA,
                           jumlah_terfilter=len(x),
                           prov_terpetakan=int((t.jumlah > 0).sum()),
                           peta_stats=peta_stats,
                           peta_svg=peta_svg,
                           heatmap_media=heatmap_media,
                           top=ada.sort_values(ukuran, ascending=False).head(10)[['Provinsi', 'jumlah', 'kritis', 'indeks']].fillna('-').values.tolist(),
                           grafik=[])

def _buat_cuplikan(teks, kata_list, panjang=150):
    teks = str(teks or '').strip()
    if not kata_list:
        potong = teks[:panjang]
        return escape(potong + ('…' if len(teks) > panjang else ''))
    # Cari kemunculan pertama dari kata kunci untuk memusatkan cuplikan
    teks_low = teks.lower()
    posisi = -1
    for k in kata_list:
        idx = teks_low.find(k.lower())
        if idx != -1 and (posisi == -1 or idx < posisi):
            posisi = idx
    if posisi == -1 or posisi < 45:
        awal, akhir = 0, panjang
    else:
        awal = max(0, posisi - 50)
        akhir = min(len(teks), awal + panjang)
        if awal > 0:
            spasi = teks.find(' ', awal)
            if spasi != -1 and spasi < posisi:
                awal = spasi + 1
    potong = teks[awal:akhir]
    if awal > 0:
        potong = '…' + potong
    if akhir < len(teks):
        potong = potong + '…'
    aman = str(escape(potong))
    pola = re.compile(r'(' + '|'.join(re.escape(k) for k in sorted(kata_list, key=len, reverse=True)) + r')', re.I)
    return Markup(pola.sub(r'<mark class="kw-hit">\1</mark>', aman))

@app.route('/jelajah')
def jelajah():
    cari = request.args.get('cari', '').strip()
    kata_list = [k for k in cari.split() if k]
    x = per_tahun(core.saring(*ambil()))
    per_hal = 50
    total = len(x)
    total_hal = max(math.ceil(total / per_hal), 1)
    hal = min(max(request.args.get('hal', 1, type=int), 1), total_hal)
    q = {k: v for k, v in request.args.items() if k != 'hal'}
    aktif = sum(1 for k in ('kategori', 'sumber', 'provinsi', 'urgensi', 'tahun') if q.get(k) and q.get(k) != SEMUA_PIL) + (1 if cari else 0)
    slice_df = x.iloc[(hal - 1) * per_hal:hal * per_hal].copy()
    baris = slice_df.to_dict('records')
    for r in baris:
        r['cuplikan'] = _buat_cuplikan(r.get('teks', ''), kata_list, panjang=150)
    return render_template('jelajah.html', pil=core.PILIHAN, q=q, cari=cari, hal=hal, total=total, total_hal=total_hal,
                           mulai=(hal - 1) * per_hal + 1 if total else 0,
                           akhir=min(hal * per_hal, total), aktif=aktif,
                           baris=baris)

@app.route('/unduh')
def unduh():
    x = per_tahun(core.saring(*ambil()))[['id', 'tanggal', 'label', 'urgensi', 'provinsi', 'sumber', 'url', 'teks']]
    return send_file(io.BytesIO(x.to_csv(index=False).encode('utf-8-sig')), mimetype='text/csv', as_attachment=True, download_name='hasil_saringan.csv')

@app.route('/detail/<int:i>')
def detail(i):
    r = df[df.id == i].iloc[0]
    return jsonify(core.rincian(i) | {'tanggal': r.tanggal[:10] or 'tidak diketahui', 'media': r.sumber})

CM_LABELS = ['Pencemaran<br>Lingkungan', 'Sampah &<br>Limbah', 'Perubahan<br>Iklim', 'Kerusakan<br>Hutan', 'Konservasi<br>Alam']
CM_LABELS_SHORT = ['Pencemaran', 'Sampah', 'Iklim', 'Hutan', 'Konservasi']
CM_MATRICES = {
    'BiLSTM': [
        [1089, 95, 37, 39, 25],
        [68, 3443, 15, 18, 54],
        [25, 27, 666, 20, 29],
        [34, 14, 31, 1448, 44],
        [14, 68, 41, 96, 1612],
    ],
    'IndoBERT': [
        [1155, 50, 27, 32, 21],
        [78, 3447, 24, 11, 38],
        [14, 16, 701, 16, 20],
        [34, 6, 30, 1470, 31],
        [9, 57, 24, 50, 1691],
    ],
}

@app.route('/model', methods=['GET', 'POST'])
def model():
    teks, hasil = request.form.get('teks', ''), None
    if request.method == 'POST' and teks.strip():
        hasil = [(n, sorted(h.items(), key=lambda p: -p[1])) for n, h in zip(('BiLSTM', 'IndoBERT'), core.prediksi(teks))]
    banding = pd.read_csv(f'{DIR}/perbandingan.csv')
    metrik_rows = []
    best_f1 = banding['f1_macro'].max() if 'f1_macro' in banding.columns else None
    for _, row in banding.iterrows():
        metrik_rows.append({
            'model': row['model'],
            'accuracy': round(row['accuracy'] * 100, 2),
            'precision': round(row['precision'] * 100, 2),
            'recall': round(row['recall'] * 100, 2),
            'f1_macro': round(row['f1_macro'] * 100, 2),
            'menit_latih': round(row['menit_latih'], 1),
            'terbaik': best_f1 is not None and row['f1_macro'] == best_f1,
        })

    # SanLab-style thick rounded grouped bar chart: Accuracy (#4f46e5) vs F1 Macro (#16b877)
    nama_models = [r['model'] for r in metrik_rows]
    g_model = go.Figure([
        go.Bar(
            name='Accuracy',
            x=nama_models,
            y=[r['accuracy'] for r in metrik_rows],
            text=[f"<b>{r['accuracy']:.2f}%</b>" for r in metrik_rows],
            textposition='outside',
            marker=dict(color='#4f46e5', cornerradius=10, line=dict(width=0)),
            hovertemplate='<b>%{x}</b><br>Accuracy: <b>%{y:.2f}%</b><extra></extra>',
        ),
        go.Bar(
            name='F1 Macro',
            x=nama_models,
            y=[r['f1_macro'] for r in metrik_rows],
            text=[f"<b>{r['f1_macro']:.2f}%</b>" for r in metrik_rows],
            textposition='outside',
            marker=dict(color='#16b877', cornerradius=10, line=dict(width=0)),
            hovertemplate='<b>%{x}</b><br>F1 Macro: <b>%{y:.2f}%</b><extra></extra>',
        ),
    ])
    rapikan_grafik(g_model, tinggi=280, legend_atas=True)
    g_model.update_layout(
        barmode='group',
        bargap=0.45,
        bargroupgap=0.18,
        margin=dict(l=46, r=20, t=44, b=36),
    )
    g_model.update_yaxes(range=[0, 108], ticksuffix='%', tickvals=[0, 50, 100])
    g_model.update_xaxes(tickfont=dict(size=13, color='#16192c'))

    cm_cards = []
    for nama in ('BiLSTM', 'IndoBERT'):
        mat = CM_MATRICES[nama]
        total_uji = sum(sum(r) for r in mat)
        cm_cards.append({
            'nama': nama,
            'labels': CM_LABELS_SHORT,
            'matrix': mat,
            'total': total_uji,
        })

    chart_model = {
        'labels': nama_models,
        'datasets': [
            {
                'label': 'Accuracy (%)',
                'data': [r['accuracy'] for r in metrik_rows],
                'backgroundColor': '#4f46e5',
                'borderRadius': 10,
                'borderSkipped': 'bottom',
                'barPercentage': 0.72,
                'categoryPercentage': 0.48,
            },
            {
                'label': 'F1 Macro (%)',
                'data': [r['f1_macro'] for r in metrik_rows],
                'backgroundColor': '#16b877',
                'borderRadius': 10,
                'borderSkipped': 'bottom',
                'barPercentage': 0.72,
                'categoryPercentage': 0.48,
            },
        ],
    }

    return render_template('model.html', metrik_rows=metrik_rows, cm_cards=cm_cards,
                           teks=teks, hasil=hasil, chart_model=chart_model, grafik=[])

@app.route('/gambar/<nama>')
def gambar(nama): return send_from_directory(DIR, nama)

if __name__ == '__main__':
    app.run(port=5000, debug=False)
