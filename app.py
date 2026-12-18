import html
import json
import time
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, UnidentifiedImageError

import inference as ml

st.set_page_config(
    page_title='ML Studio | Modul 06',
    page_icon='M',
    layout='wide',
    initial_sidebar_state='collapsed',
)

ASSETS = Path(__file__).parent / 'assets'


def render_iframe_html(html_src: str, height: int):
    if hasattr(st, 'iframe'):
        st.iframe(html_src, height=max(1, height) if height == 0 else height)
    else:
        components.html(html_src, height=height, scrolling=False)


st.markdown('<style>' + (ASSETS / 'studio.css').read_text(encoding='utf-8') + '</style>', unsafe_allow_html=True)
render_iframe_html((ASSETS / 'motion_runtime.html').read_text(encoding='utf-8'), height=0)


@st.cache_resource(show_spinner=False)
def image_model():
    return ml.load_image()


@st.cache_resource(show_spinner=False)
def text_model():
    return ml.load_text()


@st.cache_resource(show_spinner=False)
def tabular_model():
    return ml.load_tabular()


def format_bytes(num_bytes: int) -> str:
    if num_bytes <= 0:
        return '0 B'
    for unit in ('B', 'KB', 'MB', 'GB'):
        if num_bytes < 1024 or unit == 'GB':
            return f'{num_bytes:.1f} {unit}' if unit != 'B' else f'{num_bytes} B'
        num_bytes /= 1024
    return f'{num_bytes:.1f} GB'


def go(page_name: str):
    st.session_state['studio_page'] = page_name


def set_review_sample(text: str):
    st.session_state['bert_review_input'] = text


def apply_tabular_preset(fields: list[dict], overrides: dict):
    for f in fields:
        name = f['name']
        key = f'tabnet_field_{name}'
        val = overrides.get(name, f['default'])
        if f['kind'] == 'number':
            cast = int if f.get('integer') else float
            lo, hi = cast(f['min']), cast(f['max'])
            st.session_state[key] = max(lo, min(hi, cast(val)))
        else:
            options = f['options']
            st.session_state[key] = val if val in options else (f['default'] if f['default'] in options else options[0])


def hero(kicker: str, mode: str, desc: str, chips: list[tuple[str, str]]):
    headings = {
        'overview': 'Transfer learning.<br><em>Model deployment.</em>',
        'image': 'Image<br><em>classification.</em>',
        'text': 'Sentiment<br><em>classification.</em>',
        'tabular': 'Tabular<br><em>classification.</em>',
    }
    chip_html = ''.join(
        f'<span class="hero-chip"><b>{html.escape(k)}</b> {html.escape(v)}</span>'
        for k, v in chips
    )
    left, right = st.columns([1.08, 1], gap='large', vertical_alignment='center')
    with left:
        st.markdown(
            f'<div class="hero ms-in">'
            f'<div class="kicker">{html.escape(kicker)}</div>'
            f'<h1>{headings[mode]}</h1>'
            f'<p>{html.escape(desc)}</p>'
            f'<div class="hero-chips">{chip_html}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with right:
        motion_src = (ASSETS / 'motion.html').read_text(encoding='utf-8').replace('__MODE__', json.dumps(mode))
        render_iframe_html(motion_src, height=306)


def model_art(kind: str) -> str:
    if kind == 'image':
        cells = ''.join(
            f'<rect x="{44 + x * 12}" y="{25 + y * 12}" width="9" height="9" rx="2" '
            f'fill="#2563EB" opacity="{0.22 + ((x + y) % 4) * 0.2:.2f}"/>'
            for x in range(4) for y in range(4)
        )
        return (
            '<svg viewBox="0 0 240 100" aria-hidden="true">'
            '<g fill="none" stroke="#2563EB" stroke-width="1.35">'
            '<rect x="38" y="18" width="60" height="62" rx="8" stroke-opacity=".35"/>'
            '<rect x="92" y="24" width="58" height="52" rx="8" stroke-opacity=".55" fill="#FFFFFF" fill-opacity=".55"/>'
            '<rect x="142" y="31" width="58" height="38" rx="8" stroke-opacity=".85" fill="#EFF6FF"/>'
            '</g>'
            f'{cells}'
            '<path d="M108 50h14m36 0h10" stroke="#4F46E5" stroke-width="1.5" stroke-linecap="round" opacity=".55"/>'
            '<circle cx="171" cy="50" r="6" fill="#2563EB"/>'
            '</svg>'
        )
    if kind == 'text':
        nodes = ''.join(f'<circle cx="{43 + i * 50}" cy="76" r="4.5" fill="#2563EB"/>' for i in range(4))
        return (
            '<svg viewBox="0 0 240 100" aria-hidden="true">'
            '<g fill="#2563EB" fill-opacity=".12" stroke="#2563EB" stroke-opacity=".35" stroke-width="1">'
            '<rect x="22" y="16" width="42" height="20" rx="6"/>'
            '<rect x="72" y="16" width="42" height="20" rx="6"/>'
            '<rect x="122" y="16" width="42" height="20" rx="6"/>'
            '<rect x="172" y="16" width="42" height="20" rx="6"/>'
            '</g>'
            '<g stroke="#4F46E5" stroke-opacity=".58" stroke-width="1.25" fill="none">'
            '<path d="M43 36Q43 64 93 76M93 36Q93 64 193 76M143 36Q143 64 43 76M193 36Q193 64 143 76"/>'
            '</g>'
            f'{nodes}'
            '</svg>'
        )
    cells = ''.join(
        f'<rect x="{24 + x * 15}" y="{20 + y * 15}" width="12" height="12" rx="3" '
        f'fill="#2563EB" opacity="{0.18 + ((x * 2 + y) % 4) * 0.22:.2f}"/>'
        for x in range(4) for y in range(4)
    )
    return (
        '<svg viewBox="0 0 240 100" aria-hidden="true">'
        f'{cells}'
        '<g fill="none" stroke="#2563EB" stroke-opacity=".68" stroke-width="1.3">'
        '<path d="M88 50h22l22-25M110 50h22M110 50l22 25"/>'
        '<rect x="134" y="17" width="66" height="16" rx="5" fill="#EFF6FF"/>'
        '<rect x="134" y="42" width="66" height="16" rx="5" fill="#EFF6FF"/>'
        '<rect x="134" y="67" width="66" height="16" rx="5" fill="#EFF6FF"/>'
        '</g>'
        '</svg>'
    )


def ready(kind: str) -> bool:
    missing_items = ml.missing(kind)
    if missing_items:
        st.warning('Model belum siap dijalankan. Pastikan artefak model terlatih sudah tersedia dan bukan Git LFS pointer.')
        with st.expander('Artefak yang dibutuhkan', expanded=True):
            st.code('\n'.join(missing_items), language='text')
            st.caption('Unduh bobot LFS atau ekstrak artefak hasil export Modul 5 ke folder models/, lalu muat ulang model.')
        return False
    return True


def render_kpis(items: list[tuple[str, str, str]], cols_class: str = ''):
    cards = ''.join(
        f'<div class="kpi-card ms-in ms-d{min(i + 1, 4)}">'
        f'<div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value">{html.escape(value)}</div>'
        f'<div class="kpi-sub">{html.escape(sub)}</div>'
        f'</div>'
        for i, (label, value, sub) in enumerate(items)
    )
    st.markdown(f'<div class="kpi-grid {cols_class}">{cards}</div>', unsafe_allow_html=True)


def render_empty_panel(title: str, subtitle: str):
    st.markdown(
        '<div class="empty-panel ms-in">'
        '<div class="empty-icon">'
        '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 2v4m0 12v4M4.93 4.93l2.83 2.83m8.48 8.48 2.83 2.83M2 12h4m12 0h4M4.93 19.07l2.83-2.83m8.48-8.48 2.83-2.83"/>'
        '</svg>'
        '</div>'
        f'<h4>{html.escape(title)}</h4>'
        f'<p>{html.escape(subtitle)}</p>'
        '</div>',
        unsafe_allow_html=True,
    )


def render_prediction(probs: dict[str, float], title: str = 'Prediction Result', latency_ms: float | None = None, semantic_tone: bool = False):
    ranked = sorted(probs.items(), key=lambda item: item[1], reverse=True)
    top_label, top_prob = ranked[0]
    tone_cls = ''
    if semantic_tone:
        low = top_label.lower()
        if 'pos' in low:
            tone_cls = 'tone-positive'
        elif 'neg' in low:
            tone_cls = 'tone-negative'
        elif 'neu' in low:
            tone_cls = 'tone-neutral'

    latency_html = f'<span class="latency-pill">{latency_ms:.0f} ms</span>' if latency_ms is not None else ''
    rows_html = []
    for idx, (label, score) in enumerate(ranked):
        pct = max(0.0, min(100.0, score * 100.0))
        row_cls = f'prob-row top {tone_cls}' if idx == 0 else 'prob-row'
        display_name = label if any(sym in label for sym in ('≤', '>')) else label.title()
        rows_html.append(
            f'<div class="{row_cls}">'
            f'<div class="prob-head">'
            f'<span class="prob-name">{html.escape(display_name)}</span>'
            f'<span class="prob-pct">{pct:.2f}%</span>'
            f'</div>'
            f'<div class="prob-track">'
            f'<div class="prob-fill" style="width:{pct:.2f}%;animation-delay:{idx * 80}ms"></div>'
            f'</div>'
            f'</div>'
        )

    top_display = top_label if any(sym in top_label for sym in ('≤', '>')) else top_label.title()
    st.markdown(
        '<div class="panel-card ms-in">'
        f'<div class="panel-eyebrow"><span>{html.escape(title)}</span>{latency_html}</div>'
        f'<div class="pred-hero {tone_cls}">'
        '<div>'
        '<div class="pred-label-small">Predicted Class</div>'
        f'<div class="pred-class">{html.escape(top_display)}</div>'
        '</div>'
        '<div class="pred-conf">'
        f'<div class="pred-conf-val">{top_prob:.2%}</div>'
        '<div class="pred-conf-lbl">Confidence</div>'
        '</div>'
        '</div>'
        f'<div class="prob-list">{"".join(rows_html)}</div>'
        '<div class="pred-note">Skor probabilitas dihasilkan langsung dari bobot model terlatih dan bersifat indikatif untuk demonstrasi akademik.</div>'
        '</div>',
        unsafe_allow_html=True,
    )


def nice_field_label(name: str) -> str:
    labels = {
        'age': 'Age (years)',
        'workclass': 'Workclass',
        'fnlwgt': 'Final Weight (fnlwgt)',
        'education': 'Education',
        'educational-num': 'Education Years (Num)',
        'marital-status': 'Marital Status',
        'occupation': 'Occupation',
        'relationship': 'Relationship',
        'capital-gain': 'Capital Gain (USD)',
        'capital-loss': 'Capital Loss (USD)',
        'hours-per-week': 'Hours per Week',
        'native-country': 'Native Country',
    }
    return labels.get(name, name.replace('-', ' ').replace('_', ' ').title())


# ── Top Navigation Bar ───────────────────────────────────────────────────────
PAGES = ['Overview', 'Image classification', 'Text classification', 'Tabular classification']
NAV_LABELS = {
    'Overview': 'Overview',
    'Image classification': 'Image',
    'Text classification': 'Text',
    'Tabular classification': 'Tabular',
}

model_statuses = {k: ml.artifact_status(k) for k in ('image', 'text', 'tabular')}
ready_count = sum(1 for s in model_statuses.values() if s['ready'])
pill_cls = 'brand-pill' if ready_count == 3 else 'brand-pill partial'
pill_text = '3/3 MODELS READY' if ready_count == 3 else f'{ready_count}/3 MODELS READY'

with st.container(key='topnav'):
    brand_col, nav_col = st.columns([1.2, 1.5], gap='small', vertical_alignment='center')
    with brand_col:
        st.markdown(
            '<div class="brand">'
            '<div class="brandmark">M/</div>'
            '<div class="brandname">ML Studio<small>Informatics Lab · UMM</small></div>'
            f'<span class="{pill_cls}"><span class="pulse-dot"></span>{pill_text}</span>'
            '</div>',
            unsafe_allow_html=True,
        )
    with nav_col:
        page = st.radio(
            'Navigasi halaman',
            PAGES,
            format_func=NAV_LABELS.get,
            horizontal=True,
            label_visibility='collapsed',
            key='studio_page',
        )

st.markdown(
    '<div class="page-meta">'
    '<span>Machine Learning <span class="meta-sep">/</span> Modul 05–06</span>'
    '<span>Transfer Learning &amp; Live Web Inference</span>'
    '</div>',
    unsafe_allow_html=True,
)


# ── PAGE 1: OVERVIEW ─────────────────────────────────────────────────────────
if page == 'Overview':
    hero(
        'Modul 05–06 · Overview',
        'overview',
        'Studio deployment interaktif yang mengintegrasikan model ResNet101, BERT, dan TabNet hasil praktikum Modul 5 ke dalam antarmuka web modern untuk inferensi real-time.',
        [('Vision', 'ResNet101'), ('NLP', 'BERT-base'), ('Tabular', 'TabNet'), ('Runtime', 'Live Inference')],
    )

    st.markdown(
        '<div class="section-head ms-in">'
        '<div class="section-label">01 / Assignment Modul 5</div>'
        '<h2 class="section-title">Model Klasifikasi Terintegrasi</h2>'
        '<p class="section-sub">Pilih salah satu workspace di bawah untuk menguji inferensi secara langsung menggunakan bobot model terlatih.</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    entries = [
        ('01', 'ResNet101', 'Klasifikasi gestur tangan batu, gunting, dan kertas menggunakan backbone ImageNet.', 'image', 'Image classification', '224×224 · 3 Classes'),
        ('02', 'BERT-base', 'Analisis sentimen ulasan produk berbahasa Inggris hasil full fine-tuning.', 'text', 'Text classification', '128 Tokens · 3 Classes'),
        ('03', 'TabNet', 'Klasifikasi kategori pendapatan dengan perbandingan transfer learning vs from scratch.', 'tabular', 'Tabular classification', '98 Features · 2 Classes'),
    ]

    cols = st.columns(3, gap='medium')
    for idx, (col, (num, name, desc, key, destination, spec)) in enumerate(zip(cols, entries)):
        with col:
            st_info = model_statuses[key]
            ok = st_info['ready']
            acc_text = ''
            try:
                m = ml.metadata(key)
                if 'accuracy' in m:
                    acc_text = f"Acc {m['accuracy']:.1%}"
                elif 'metrics' in m and m['metrics']:
                    acc_text = f"Acc {m['metrics'][0]['accuracy']:.1%}"
            except Exception:
                acc_text = ''

            acc_html = f'<span class="acc-badge">{html.escape(acc_text)}</span>' if acc_text else ''
            state_label = 'Ready' if ok else 'Missing artifact'
            status_cls = 'status-pill yes' if ok else 'status-pill'

            st.markdown(
                f'<div class="tile ms-in ms-d{idx + 1}">'
                f'<div class="index"><span>MODEL / {num}</span>{acc_html}</div>'
                f'<div class="art">{model_art(key)}</div>'
                f'<h3>{html.escape(name)}</h3>'
                f'<p>{html.escape(desc)}</p>'
                f'<div class="tile-meta">'
                f'<span class="tile-spec">{html.escape(spec)}</span>'
                f'<span class="{status_cls}">{state_label}</span>'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            st.button('Buka workspace →', key='open_' + key, on_click=go, args=(destination,), use_container_width=True)

    st.markdown(
        '<div class="section-head ms-in">'
        '<div class="section-label">02 / Modul 6 · Web Model Deployment</div>'
        '<h2 class="section-title">Deployment Pipeline</h2>'
        '<p class="section-sub">Setiap prediksi melewati tahapan preprocessing yang identik dengan fase evaluasi notebook Modul 5.</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="workflow ms-in ms-d2">'
        '<div class="workflow-step"><span class="workflow-num">01</span><b>Input Validation</b><span>Unggah citra RGB, teks ulasan, atau fitur tabel terstruktur.</span></div>'
        '<div class="workflow-step"><span class="workflow-num">02</span><b>Preprocessing</b><span>Resize 224×224, tokenisasi BERT, atau transformasi skema fitur.</span></div>'
        '<div class="workflow-step"><span class="workflow-num">03</span><b>Model Inference</b><span>Eksekusi bobot model terlatih secara lokal tanpa simulasi.</span></div>'
        '<div class="workflow-step"><span class="workflow-num">04</span><b>Probability Output</b><span>Distribusi probabilitas terurut beserta skor kepercayaan kelas.</span></div>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.caption('Catatan: Semua inferensi menggunakan artefak model terlatih asli. Aplikasi pendamping Iris (Flask) tersedia di folder extra_model/.')


# ── PAGE 2: IMAGE CLASSIFICATION (RESNET101) ─────────────────────────────────
elif page == 'Image classification':
    hero(
        '01 · Assignment 1 · ResNet101',
        'image',
        'Arsitektur ResNet101 dengan backbone pretrained ImageNet yang dibekukan dan classification head tiga kelas (Paper, Rock, Scissors).',
        [('Backbone', 'ResNet101'), ('Input', '224×224 RGB'), ('Classes', 'Paper · Rock · Scissors')],
    )
    available = ready('image')
    meta = None
    if available:
        meta = ml.metadata('image')
        render_kpis([
            ('Test Accuracy', f"{meta['accuracy']:.2%}", 'Evaluasi test set Modul 5'),
            ('Macro F1-Score', f"{meta['macro_f1']:.2%}", 'Rata-rata seimbang 3 kelas'),
            ('Test Samples', f"{meta['test_size']:,}", 'Citra uji independen'),
            ('Input Spec', f"{meta['image_size'][0]}×{meta['image_size'][1]}", 'RGB · Bilinear resize'),
        ])

    left, right = st.columns([1.12, 1], gap='large')
    with left:
        st.markdown('<div class="section-label">INPUT WORKSPACE</div>', unsafe_allow_html=True)
        st.subheader('Unggah Gambar Gestur Tangan')
        upload = st.file_uploader(
            'Pilih file gambar (JPG, JPEG, PNG, WEBP)',
            type=['jpg', 'jpeg', 'png', 'webp'],
            key='resnet_uploader',
        )
        image = None
        if upload:
            try:
                image = Image.open(upload)
                if image.width * image.height > 20_000_000:
                    raise ValueError('Resolusi gambar terlalu besar (maksimal 20 MP).')
                image.load()
                st.markdown(
                    '<div class="img-meta-bar">'
                    f'<span class="img-meta-chip">{html.escape(upload.name)}</span>'
                    f'<span class="img-meta-chip">{image.width} × {image.height} px</span>'
                    f'<span class="img-meta-chip">{html.escape(image.mode)}</span>'
                    '</div>',
                    unsafe_allow_html=True,
                )
                st.image(image, use_container_width=True)
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                st.error(f'Gambar tidak dapat dibaca: {exc}')
                image = None

        run = st.button(
            'Classify Image',
            type='primary',
            disabled=not available or image is None,
            use_container_width=True,
            key='run_image_btn',
        )

    with right:
        st.markdown('<div class="section-label">INFERENCE OUTPUT</div>', unsafe_allow_html=True)
        if run and image is not None and meta is not None:
            try:
                t0 = time.perf_counter()
                with st.spinner('Menjalankan inferensi ResNet101...'):
                    probs = ml.predict_image(image_model(), image, meta)
                elapsed_ms = (time.perf_counter() - t0) * 1000
                render_prediction(probs, title='ResNet101 Prediction', latency_ms=elapsed_ms)
            except Exception as exc:
                st.error(f'Inference gagal: {exc}')
        else:
            render_empty_panel(
                'Menunggu Input Gambar',
                'Unggah gambar gestur batu, gunting, atau kertas di panel kiri lalu klik Classify Image.',
            )
        st.markdown(
            '<div class="spec-bar">Pipeline: EXIF transpose → RGB conversion → Bilinear resize 224×224 → In-model ResNet preprocessing (augmentasi nonaktif).</div>',
            unsafe_allow_html=True,
        )


# ── PAGE 3: TEXT CLASSIFICATION (BERT) ───────────────────────────────────────
elif page == 'Text classification':
    hero(
        '02 · Assignment 2 · BERT',
        'text',
        'BERT-base-uncased hasil full fine-tuning untuk klasifikasi tiga kelas sentimen ulasan produk berbahasa Inggris (Negative, Neutral, Positive).',
        [('Model', 'BERT-base-uncased'), ('Max Length', '128 Tokens'), ('Classes', 'Neg · Neu · Pos')],
    )
    available = ready('text')
    meta = None
    if available:
        meta = ml.metadata('text')
        render_kpis([
            ('Test Accuracy', f"{meta['accuracy']:.2%}", 'Evaluasi test set Modul 5'),
            ('Macro F1-Score', f"{meta['macro_f1']:.2%}", 'Rata-rata 3 kelas sentimen'),
            ('Test Samples', f"{meta['test_size']:,}", 'Ulasan produk teranotasi'),
            ('Max Sequence', f"{meta['max_length']} tok", 'WordPiece tokenizer asli'),
        ])

    if 'bert_review_input' not in st.session_state:
        st.session_state['bert_review_input'] = ''

    left, right = st.columns([1.15, 1], gap='large')
    with left:
        st.markdown('<div class="section-label">INPUT WORKSPACE</div>', unsafe_allow_html=True)
        st.subheader('Ulasan Produk (Bahasa Inggris)')

        sample_cols = st.columns(3, gap='small')
        with sample_cols[0]:
            st.button(
                'Contoh Positif',
                key='sample_pos',
                on_click=set_review_sample,
                args=('I absolutely love this product! Best purchase ever, works amazingly well and highly recommended.',),
                use_container_width=True,
            )
        with sample_cols[1]:
            st.button(
                'Contoh Netral',
                key='sample_neu',
                on_click=set_review_sample,
                args=('The package arrived as scheduled and works fine for basic use, though nothing particularly stands out.',),
                use_container_width=True,
            )
        with sample_cols[2]:
            st.button(
                'Contoh Negatif',
                key='sample_neg',
                on_click=set_review_sample,
                args=('Terrible product. It broke on the first day and customer support ignored my messages.',),
                use_container_width=True,
            )

        review = st.text_area(
            'Masukkan teks ulasan produk dalam bahasa Inggris',
            height=190,
            max_chars=4000,
            placeholder='Example: The product works reliably and arrived well packaged.',
            key='bert_review_input',
        )
        words = len(review.split()) if review.strip() else 0
        st.caption(f'{len(review):,} / 4,000 karakter · {words} kata')

        run = st.button(
            'Analyze Sentiment',
            type='primary',
            disabled=not available or not review.strip(),
            use_container_width=True,
            key='run_text_btn',
        )

    with right:
        st.markdown('<div class="section-label">INFERENCE OUTPUT</div>', unsafe_allow_html=True)
        if run and meta is not None:
            try:
                t0 = time.perf_counter()
                with st.spinner('Menjalankan inferensi BERT...'):
                    probs = ml.predict_text(text_model(), review, meta)
                elapsed_ms = (time.perf_counter() - t0) * 1000
                render_prediction(probs, title='BERT Sentiment Analysis', latency_ms=elapsed_ms, semantic_tone=True)
            except Exception as exc:
                st.error(f'Inference gagal: {exc}')
        else:
            render_empty_panel(
                'Menunggu Teks Ulasan',
                'Ketik ulasan produk berbahasa Inggris atau pilih salah satu contoh cepat di sebelah kiri, lalu klik Analyze Sentiment.',
            )
        st.markdown(
            '<div class="spec-bar">Pipeline: Lowercase → Whitespace normalization → BERT WordPiece tokenizer → Truncation 128 tokens → Softmax logits.</div>',
            unsafe_allow_html=True,
        )


# ── PAGE 4: TABULAR CLASSIFICATION (TABNET) ──────────────────────────────────
else:
    hero(
        '03 · Assignment 3 · TabNet',
        'tabular',
        'TabNet dengan self-supervised pre-training dan supervised fine-tuning untuk klasifikasi kategori pendapatan, dibandingkan langsung terhadap baseline from scratch.',
        [('Architecture', 'TabNet'), ('Encoded Features', '98'), ('Comparison', 'Transfer vs Scratch')],
    )
    available = ready('tabular')
    st.caption('Demonstrasi akademik menggunakan profil sintetis atau anonim, bukan alat pengambilan keputusan ekonomi atau pekerjaan.')

    if available:
        meta = ml.metadata('tabular')
        metrics_list = meta.get('metrics', [])
        if len(metrics_list) >= 2:
            tl_m, sc_m = metrics_list[0], metrics_list[1]
            acc_diff = (tl_m['accuracy'] - sc_m['accuracy']) * 100
            diff_badge = f'<span class="kpi-delta">+{acc_diff:.2f}% acc</span>' if acc_diff >= 0 else ''
            st.markdown(
                '<div class="compare-grid ms-in">'
                '<div class="compare-card primary">'
                '<div class="compare-head">'
                f'<span class="compare-title">{html.escape(tl_m["model"])} {diff_badge}</span>'
                '<span class="compare-tag">PRE-TRAINED</span>'
                '</div>'
                '<div class="compare-metrics">'
                f'<div><small>Accuracy</small><strong>{tl_m["accuracy"]:.2%}</strong></div>'
                f'<div><small>Macro F1</small><strong>{tl_m["macro_f1"]:.2%}</strong></div>'
                f'<div><small>Weighted F1</small><strong>{tl_m["weighted_f1"]:.2%}</strong></div>'
                '</div>'
                '</div>'
                '<div class="compare-card">'
                '<div class="compare-head">'
                f'<span class="compare-title">{html.escape(sc_m["model"])}</span>'
                '<span class="compare-tag">BASELINE</span>'
                '</div>'
                '<div class="compare-metrics">'
                f'<div><small>Accuracy</small><strong>{sc_m["accuracy"]:.2%}</strong></div>'
                f'<div><small>Macro F1</small><strong>{sc_m["macro_f1"]:.2%}</strong></div>'
                f'<div><small>Weighted F1</small><strong>{sc_m["weighted_f1"]:.2%}</strong></div>'
                '</div>'
                '</div>'
                '</div>',
                unsafe_allow_html=True,
            )

        spec_parts = [f"Encoded features: {meta['encoded_features']}", f"Input schema fields: {len(meta['fields'])}"]
        if meta.get('test_size', 0) > 0:
            spec_parts.insert(0, f"Test samples: {meta['test_size']:,}")
        st.caption(' · '.join(spec_parts))

        # Initialize session state defaults for tabular fields
        for f in meta['fields']:
            key = f'tabnet_field_{f["name"]}'
            if key not in st.session_state:
                if f['kind'] == 'number':
                    cast = int if f.get('integer') else float
                    st.session_state[key] = cast(f['default'])
                else:
                    st.session_state[key] = f['default'] if f['default'] in f['options'] else f['options'][0]

        preset_cols = st.columns(3, gap='small')
        with preset_cols[0]:
            st.button(
                'Preset: Profil Senior (>50K)',
                key='preset_high',
                on_click=apply_tabular_preset,
                args=(meta['fields'], {
                    'age': 46, 'workclass': 'Private', 'fnlwgt': 195000,
                    'education': 'Masters', 'educational-num': 14,
                    'marital-status': 'Married-civ-spouse', 'occupation': 'Exec-managerial',
                    'relationship': 'Husband', 'capital-gain': 15024, 'capital-loss': 0,
                    'hours-per-week': 50, 'native-country': 'United-States',
                }),
                use_container_width=True,
            )
        with preset_cols[1]:
            st.button(
                'Preset: Profil Entry-Level (≤50K)',
                key='preset_low',
                on_click=apply_tabular_preset,
                args=(meta['fields'], {
                    'age': 23, 'workclass': 'Private', 'fnlwgt': 160000,
                    'education': 'HS-grad', 'educational-num': 9,
                    'marital-status': 'Never-married', 'occupation': 'Other-service',
                    'relationship': 'Own-child', 'capital-gain': 0, 'capital-loss': 0,
                    'hours-per-week': 32, 'native-country': 'United-States',
                }),
                use_container_width=True,
            )
        with preset_cols[2]:
            st.button(
                'Reset Default Schema',
                key='preset_reset',
                on_click=apply_tabular_preset,
                args=(meta['fields'], {}),
                use_container_width=True,
            )

        with st.form('income'):
            st.markdown('<div class="section-label">INPUT FEATURES</div>', unsafe_allow_html=True)
            st.subheader('Profil Data Tabular')
            row = {}
            cols = st.columns(3, gap='medium')
            for i, f in enumerate(meta['fields']):
                key = f'tabnet_field_{f["name"]}'
                label = nice_field_label(f['name'])
                with cols[i % 3]:
                    if f['kind'] == 'number':
                        cast = int if f.get('integer') else float
                        row[f['name']] = st.number_input(
                            label,
                            min_value=cast(f['min']),
                            max_value=cast(f['max']),
                            step=cast(1) if f.get('integer') else 0.1,
                            key=key,
                        )
                    else:
                        row[f['name']] = st.selectbox(label, f['options'], key=key)

            run = st.form_submit_button('Predict Income Category', type='primary', use_container_width=True)

        if run:
            try:
                t0 = time.perf_counter()
                with st.spinner('Menjalankan TabNet (Transfer Learning & Baseline)...'):
                    tl, baseline = ml.predict_tabular(tabular_model(), row, meta)
                elapsed_ms = (time.perf_counter() - t0) * 1000

                if baseline is not None:
                    tl_top = max(tl, key=tl.get)
                    bs_top = max(baseline, key=baseline.get)
                    if tl_top == bs_top:
                        st.markdown(
                            f'<div class="agree-banner ms-in">✓ Kedua model sepakat memprediksi kategori <strong>{html.escape(tl_top)}</strong></div>',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f'<div class="agree-banner diff ms-in">≠ Prediksi berbeda: Transfer Learning ({html.escape(tl_top)}) vs From Scratch ({html.escape(bs_top)})</div>',
                            unsafe_allow_html=True,
                        )

                a, b = st.columns(2, gap='medium')
                with a:
                    render_prediction(tl, title='TabNet · Transfer Learning', latency_ms=elapsed_ms)
                with b:
                    if baseline is not None:
                        render_prediction(baseline, title='TabNet · From Scratch (Baseline)', latency_ms=elapsed_ms)
                    else:
                        render_empty_panel('Baseline Tidak Tersedia', 'File tabnet_scratch.zip belum ditempatkan di folder models/.')
            except Exception as exc:
                st.error(f'Inference gagal: {exc}')
    else:
        st.caption('Form akan dibentuk secara dinamis dari skema fitur yang diekspor dari data training.')


# ── System Diagnostics & Footer ──────────────────────────────────────────────
st.markdown('<div style="height:12px"></div>', unsafe_allow_html=True)
with st.expander('Diagnostics & Status Artefak Model'):
    diag_cols = st.columns(3, gap='medium')
    for col, (key, name) in zip(diag_cols, [('image', 'ResNet101'), ('text', 'BERT-base'), ('tabular', 'TabNet')]):
        info = model_statuses[key]
        status_cls = 'status-pill yes' if info['ready'] else 'status-pill'
        state_txt = 'Ready' if info['ready'] else ('LFS Pointer' if info['lfs_pointers'] else 'Missing')
        with col:
            st.markdown(
                '<div class="diag-card">'
                f'<div class="diag-title"><span>{html.escape(name)}</span><span class="{status_cls}">{state_txt}</span></div>'
                f'<div class="diag-meta">Size: {format_bytes(info["total_bytes"])} · Files: {len(info["files"])}</div>'
                '</div>',
                unsafe_allow_html=True,
            )
    st.markdown('<div style="height:10px"></div>', unsafe_allow_html=True)
    if st.button('Muat ulang cache model', key='reload_models'):
        st.cache_resource.clear()
        st.rerun()

st.markdown(
    '<div class="studio-footer">'
    '<span>ML Studio · Praktikum Machine Learning · Informatika UMM</span>'
    '<span>Modul 05 &amp; 06 · Transfer Learning &amp; Web Deployment</span>'
    '</div>',
    unsafe_allow_html=True,
)
