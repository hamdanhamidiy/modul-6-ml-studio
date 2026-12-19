import hashlib
import html
import json
import time
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

import inference as ml
from extra_model import iris

st.set_page_config(
    page_title='ML Studio | Modul 06',
    page_icon='M',
    layout='wide',
    initial_sidebar_state='collapsed',
)

ASSETS = Path(__file__).parent / 'assets'


def compact_html(markup: str) -> str:
    return ' '.join(line.strip() for line in markup.splitlines() if line.strip())


st.markdown('<style>' + (ASSETS / 'studio.css').read_text(encoding='utf-8') + '</style>', unsafe_allow_html=True)
st.markdown('<style>' + (ASSETS / 'edition.css').read_text(encoding='utf-8') + '</style>', unsafe_allow_html=True)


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


# ── Bespoke Overview Stage & Mobile Inline Previews ──────────────────────────
def load_gesture_svg() -> str:
    return compact_html((ASSETS / 'gesture.svg').read_text(encoding='utf-8'))


def build_sticky_stage_html(gesture_svg: str) -> str:
    return compact_html(f"""
    <div class="labstage" aria-hidden="true">
      <div class="labpane labphoto">
        <div class="labquote-pill">Vision View</div>
        <div class="labphoto-window">
          <div class="labphoto-svg">{gesture_svg}</div>
          <div class="labphoto-bar">
            <span>01 / ResNet101</span>
            <span class="labphoto-classes">
              <span>Batu</span>
              <span class="is-active">Gunting</span>
              <span>Kertas</span>
            </span>
          </div>
        </div>
      </div>

      <div class="labpane labquote">
        <div class="labquote-pill">Review View</div>
        <div class="labquote-window">
          <div class="labwin-chrome">
            <span class="labwin-dots"><i></i><i></i><i></i></span>
            <span>02 / BERT · Contoh ulasan input</span>
          </div>
          <div class="labquote-inner">
            <div class="labquote-body">
              &ldquo;The sound is <span class="labquote-hl hl-a">clear</span>,
              but the battery <span class="labquote-hl hl-b">barely lasts a day</span>.&rdquo;
            </div>
            <div class="labquote-tokens">
              <span class="labtok">[CLS]</span>
              <span class="labtok">sound</span>
              <span class="labtok hi">clear</span>
              <span class="labtok">battery</span>
              <span class="labtok hi">barely</span>
              <span class="labtok hi">lasts</span>
              <span class="labtok">[SEP]</span>
            </div>
          </div>
          <div class="labpane-foot">
            <span>Contoh masukan Inggris · bukan atribusi model</span>
            <span>128 tok</span>
          </div>
        </div>
      </div>

      <div class="labpane labtable">
        <div class="labquote-pill">Tabular View</div>
        <div class="labtable-window">
          <div class="labwin-chrome">
            <span class="labwin-dots"><i></i><i></i><i></i></span>
            <span>03 / TabNet · Contoh profil input</span>
          </div>
          <div class="labtable-inner">
            <div class="labtable-dl-wrap">
              <div class="labtable-sweep"></div>
              <dl>
                <dt>Usia</dt><dd>46 tahun</dd>
                <dt>Pendidikan</dt><dd>Masters</dd>
                <dt>Pekerjaan</dt><dd>Exec-managerial</dd>
                <dt>Jam kerja</dt><dd>50 per minggu</dd>
              </dl>
            </div>
            <div class="labtable-tracks">
              <div class="labtable-track tl"><span>Transfer Learning</span><span>Pre-trained</span></div>
              <div class="labtable-track"><span>From Scratch</span><span>Baseline</span></div>
            </div>
          </div>
          <div class="labtable-foot">
            <span>12 atribut skema · bukan hasil prediksi</span>
            <span>2 metode</span>
          </div>
        </div>
      </div>
    </div>
    """)


def build_mobile_inline_preview(key: str, gesture_svg: str) -> str:
    if key == 'image':
        return compact_html(f"""
        <div class="lab-mobile-preview" aria-hidden="true">
          <div class="lab-mobile-svg">{gesture_svg}</div>
          <div class="labphoto-bar">
            <span>ResNet101</span>
            <span class="labphoto-classes"><span>Batu</span><span class="is-active">Gunting</span><span>Kertas</span></span>
          </div>
        </div>
        """)
    if key == 'text':
        return compact_html("""
        <div class="lab-mobile-preview" aria-hidden="true" style="background:#0F172A;color:#FFFFFF;padding:18px;">
          <div style="font:500 11.5px/1.2 var(--mono);color:#93C5FD;letter-spacing:.05em;text-transform:uppercase;margin-bottom:10px;">Contoh ulasan input</div>
          <div class="labquote-body">
            &ldquo;The sound is <span class="labquote-hl hl-a">clear</span>,
            but the battery <span class="labquote-hl hl-b">barely lasts a day</span>.&rdquo;
          </div>
        </div>
        """)
    return compact_html("""
    <div class="lab-mobile-preview" aria-hidden="true" style="background:#FFFFFF;padding:14px 16px;">
      <div style="font:500 11.5px/1.2 var(--mono);color:#1D4ED8;letter-spacing:.05em;text-transform:uppercase;margin-bottom:8px;">Contoh profil input</div>
      <dl>
        <dt>Usia</dt><dd>46 tahun</dd>
        <dt>Pendidikan</dt><dd>Masters</dd>
        <dt>Jam kerja</dt><dd>50 per minggu</dd>
      </dl>
    </div>
    """)


def render_task_header(
    kicker: str,
    title: str,
    subtitle: str,
    desc: str,
    spec_items: list[tuple[str, str]],
    eval_html: str = '',
):
    st.markdown(
        compact_html(f"""
        <div class="mltask">
          <small>{html.escape(kicker)}</small>
          <h1>{html.escape(title)}</h1>
          <p>{html.escape(subtitle)}</p>
        </div>
        """),
        unsafe_allow_html=True,
    )
    with st.expander('Tentang model & evaluasi Modul 5'):
        st.write(desc)
        st.caption(' · '.join(f'{k}: {v}' for k, v in spec_items))
        if eval_html:
            st.markdown(eval_html, unsafe_allow_html=True)
            st.caption(
                'Catatan: metrik evaluasi di atas berasal dari data uji Modul 5 dan terpisah dari probabilitas prediksi input saat ini.'
            )


def ready(kind: str) -> bool:
    missing_items = ml.missing(kind)
    if missing_items:
        st.warning(
            'Model belum siap dijalankan. Pastikan berkas artefak terlatih sudah tersedia di folder models/ dan bukan pointer Git LFS.'
        )
        with st.expander('Berkas artefak yang dibutuhkan', expanded=True):
            st.code('\n'.join(missing_items), language='text')
            st.caption(
                'Langkah pemulihan: jalankan `git lfs pull` atau salin hasil ekspor Modul 5 ke folder `models/`, lalu klik Muat ulang cache model di bagian Diagnostik.'
            )
        return False
    return True


def render_empty_panel(title: str, subtitle: str, tag: str = 'SIAP DIUJI', stale: bool = False):
    cls = 'empty-panel stale' if stale else 'empty-panel'
    st.markdown(
        compact_html(f"""
        <div class="{cls}">
          <div class="empty-tag">{html.escape(tag)}</div>
          <h4>{html.escape(title)}</h4>
          <p>{html.escape(subtitle)}</p>
        </div>
        """),
        unsafe_allow_html=True,
    )


def build_prediction_html(
    probs: dict[str, float],
    title: str = 'Hasil Prediksi',
    latency_ms: float | None = None,
    semantic_tone: bool = False,
    fixed_order: list[str] | None = None,
) -> str:
    top_label = max(probs, key=probs.get)
    top_prob = probs[top_label]
    if fixed_order:
        ordered = [(lbl, probs[lbl]) for lbl in fixed_order if lbl in probs]
        ordered += [(k, v) for k, v in probs.items() if k not in fixed_order]
    else:
        ordered = sorted(probs.items(), key=lambda item: item[1], reverse=True)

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
    for label, score in ordered:
        pct = max(0.0, min(100.0, score * 100.0))
        is_top = label == top_label
        row_cls = f'prob-row top {tone_cls}' if is_top else 'prob-row'
        display_name = label if any(sym in label for sym in ('≤', '>')) else label.title()
        rows_html.append(
            f'<div class="{row_cls}">'
            f'<div class="prob-head">'
            f'<span class="prob-name">{html.escape(display_name)}</span>'
            f'<span class="prob-pct">{pct:.2f}%</span>'
            f'</div>'
            f'<div class="prob-track">'
            f'<div class="prob-fill" style="width:{pct:.2f}%"></div>'
            f'</div>'
            f'</div>'
        )

    top_display = top_label if any(sym in top_label for sym in ('≤', '>')) else top_label.title()
    return compact_html(f"""
    <div class="panel-card">
      <div class="panel-eyebrow">
        <span>{html.escape(title)}</span>
        {latency_html}
      </div>
      <div class="pred-hero {tone_cls}">
        <div>
          <div class="pred-label-small">Kelas prediksi</div>
          <div class="pred-class">{html.escape(top_display)}</div>
        </div>
        <div class="pred-conf">
          <div class="pred-conf-val">{top_prob:.2%}</div>
          <div class="pred-conf-lbl">Probabilitas</div>
        </div>
      </div>
      <div class="prob-list">{''.join(rows_html)}</div>
      <div class="pred-note">
        Probabilitas dihitung langsung dari bobot model terlatih untuk input ini dan berbeda dari akurasi evaluasi test set.
      </div>
    </div>
    """)


def render_prediction(
    probs: dict[str, float],
    title: str = 'Hasil Prediksi',
    latency_ms: float | None = None,
    semantic_tone: bool = False,
    fixed_order: list[str] | None = None,
):
    st.markdown(
        build_prediction_html(
            probs,
            title=title,
            latency_ms=latency_ms,
            semantic_tone=semantic_tone,
            fixed_order=fixed_order,
        ),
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
PAGES = ['Overview', 'Image classification', 'Text classification', 'Tabular classification', 'Iris']
NAV_LABELS = {
    'Overview': 'Beranda',
    'Image classification': 'Gambar',
    'Text classification': 'Teks',
    'Tabular classification': 'Tabular',
    'Iris': 'Iris',
}

model_statuses = {k: ml.artifact_status(k) for k in ('image', 'text', 'tabular')}
model_statuses['iris'] = {'ready': iris.ARTIFACT.is_file(), 'files': ['iris.json'],
                          'total_bytes': iris.ARTIFACT.stat().st_size if iris.ARTIFACT.is_file() else 0,
                          'lfs_pointers': []}
ready_count = sum(1 for s in model_statuses.values() if s['ready'])
status_pill_cls = 'nav-status-pill' if ready_count == 4 else 'nav-status-pill warn'
status_pill_txt = f'{ready_count}/4 berkas model'

with st.container(key='topnav'):
    brand_col, nav_col, right_col = st.columns([0.85, 2.5, 0.95], gap='small', vertical_alignment='center')
    with brand_col:
        st.markdown(
            compact_html("""
            <div class="brand">
              <span class="brand-icon" aria-hidden="true">
                <svg width="22" height="22" viewBox="0 0 24 24" fill="none">
                  <rect x="2.5" y="2.5" width="7" height="19" rx="2" fill="currentColor"/>
                  <path d="M13 3.5H16.5C19.5376 3.5 22 5.96243 22 9V15C22 18.0376 19.5376 20.5 16.5 20.5H13V3.5Z" fill="#2563EB"/>
                </svg>
              </span>
              <span class="brandname">ML Studio</span>
            </div>
            """),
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
    with right_col:
        st.markdown(
            compact_html(f"""
            <div class="nav-right">
              
              <span class="{status_pill_cls}">{html.escape(status_pill_txt)}</span>
            </div>
            """),
            unsafe_allow_html=True,
        )


# ── PAGE 1: BERANDA (OVERVIEW) ───────────────────────────────────────────────
if page == 'Overview':
    gesture_svg = load_gesture_svg()
    st.markdown(
        compact_html(f"""
        <section class="id-hero" aria-label="Pengantar ML Studio">
          <div class="id-hero-left">
            <div>
              <span class="hex-tag">Informatika UMM &middot; Modul 06</span>
              <h1>Uji model dengan data sendiri.</h1>
            </div>
            <div class="id-hero-bottom">
              <p>Kenali gestur tangan, analisis ulasan, bandingkan pendapatan, atau tentukan spesies bunga Iris.</p>
              <a class="id-hero-cta" href="#model-studio" target="_self">
                <span>Pilih model</span>
                <svg width="15" height="15" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                  <path d="M8 3v10m0 0-4-4m4 4 4-4" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
                </svg>
              </a>
            </div>
          </div>
          <div class="id-hero-right" aria-hidden="true">
            <span class="hex-tag id-float-tag t1">ResNet101</span>
            <span class="hex-tag id-float-tag t2">BERT-Base</span>
            <span class="hex-tag id-float-tag t3">TabNet</span>
            {gesture_svg}
          </div>
        </section>
        """),
        unsafe_allow_html=True,
    )

    demos = [
        ('image', 'ResNet101', 'Gestur tangan', 'Unggah foto tangan untuk mengenali batu, gunting, atau kertas.', 'Uji gambar', '224×224 RGB · 3 Kelas'),
        ('text', 'BERT', 'Sentimen ulasan', 'Tulis ulasan produk berbahasa Inggris untuk melihat sentimennya.', 'Uji teks', 'WordPiece 128 · English'),
        ('tabular', 'TabNet', 'Kategori pendapatan', 'Isi satu profil dan bandingkan dua metode pelatihan TabNet.', 'Uji data', '12 Atribut · 2 Metode'),
    ]

    with st.container(key='labshow'):
        st.markdown(
            compact_html("""
            <div class="dark-band-head" id="model-studio">
              <h2>Pilih data uji<span class="muted-line">Tiga tugas Modul 5 dan satu eksperimen Iris.</span></h2>
            </div>
            """),
            unsafe_allow_html=True,
        )
        menu, visual = st.columns([4.4, 6.6], gap='large')
        with menu:
            for idx, (key, name, title, desc, button, spec) in enumerate(demos, 1):
                with st.container(key='lab' + key):
                    note = '' if model_statuses[key]['ready'] else ' <span class="labwarn">&middot; Periksa berkas model</span>'
                    st.markdown(
                        compact_html(f"""
                        <div class="labstep">
                          <span class="labstep-idx">0{idx} / {html.escape(name)}{note}</span>
                          <h3>{html.escape(title)}</h3>
                          <p>{html.escape(desc)}</p>
                          {build_mobile_inline_preview(key, gesture_svg)}
                        </div>
                        """),
                        unsafe_allow_html=True,
                    )
                    st.button(
                        button + ' →',
                        key='open_' + key,
                        on_click=go,
                        args=(PAGES[idx],),
                    )
        with visual:
            st.markdown(build_sticky_stage_html(gesture_svg), unsafe_allow_html=True)

    with st.container(key='iris_feature'):
        intro, action = st.columns([3, 1], vertical_alignment='center')
        with intro:
            st.markdown('<div class="iris-title"><small>04 / Regresi logistik</small><h2>Spesies bunga Iris</h2><p>Ukur kelopak dan mahkota untuk membedakan tiga spesies bunga.</p></div>', unsafe_allow_html=True)
        with action:
            st.button('Uji Iris →', key='open_iris', on_click=go, args=('Iris',), use_container_width=True)

    with st.expander('Bagaimana prediksi dibuat?'):
        st.write(
            'Aplikasi memvalidasi masukan lalu menyiapkan data sesuai tahap pelatihan Modul 5 '
            '(resize 224×224 RGB untuk ResNet101, tokenisasi WordPiece 128 token untuk BERT, dan transformasi 98 fitur untuk TabNet). '
            'Model kemudian menghitung skor probabilitas untuk setiap kelas secara langsung dari bobot terlatih. '
            'Skor satu prediksi berbeda dari akurasi pengujian model.'
        )


# ── PAGE 2: KLASIFIKASI GAMBAR (RESNET101) ───────────────────────────────────
elif page == 'Image classification':
    available = ready('image')
    meta = ml.metadata('image') if available else None
    eval_html = ''
    if meta:
        eval_html = compact_html(f"""
        <div class="eval-strip">
          <div class="eval-item"><small>Akurasi uji</small><strong>{meta['accuracy']:.2%}</strong></div>
          <div class="eval-item"><small>Macro F1</small><strong>{meta['macro_f1']:.2%}</strong></div>
          <div class="eval-item"><small>Sampel uji</small><strong>{meta['test_size']:,}</strong></div>
          <div class="eval-item"><small>Masukan</small><strong>{meta['image_size'][0]}&times;{meta['image_size'][1]} RGB</strong></div>
        </div>
        """)

    render_task_header(
        '01 · ResNet101',
        'Klasifikasi gestur tangan',
        'Pilih contoh, unggah foto, atau gunakan kamera untuk melihat distribusi probabilitas ResNet101.',
        'ResNet101 dengan backbone pretrained ImageNet yang dibekukan dan classification head tiga kelas (Paper, Rock, Scissors). '
        'Pipeline: EXIF transpose, konversi RGB, bilinear resize 224×224, lalu praproses internal ResNet tanpa augmentasi.',
        [('Backbone', 'ResNet101'), ('Input', '224×224 RGB'), ('Kelas', 'Paper · Rock · Scissors')],
        eval_html=eval_html,
    )

    left, right = st.columns([1.08, 1], gap='large')
    with left:
        st.markdown(
            '<div class="ws-step-head"><span class="ws-step-num">1</span><span class="ws-step-title">Pilih foto gestur tangan</span><span class="ws-step-sub">Masukan</span></div>',
            unsafe_allow_html=True,
        )
        source = st.radio('Sumber gambar', ['Contoh', 'Unggah', 'Kamera'], horizontal=True)
        image = img_fp = upload = None
        if source == 'Contoh':
            samples = {'Batu': 'rock', 'Gunting': 'scissors', 'Kertas': 'paper'}
            selected = st.session_state.setdefault('gesture_sample', 'Batu')
            for col, (label, slug) in zip(st.columns(3), samples.items()):
                path = ASSETS / 'samples' / f'{slug}.png'
                with col:
                    if not path.is_file():
                        st.warning(f'Foto {label} tidak tersedia.')
                        continue
                    st.image(str(path), use_container_width=True)
                    st.button(label, key=f'choose_{slug}', use_container_width=True,
                              type='primary' if selected == label else 'secondary',
                              on_click=st.session_state.update, args=({'gesture_sample': label},))
                    if selected == label:
                        with Image.open(path) as photo:
                            image = photo.copy()
                        img_fp = hashlib.sha256(path.read_bytes()).hexdigest()
            st.caption(
                f'Pilihan Anda · **{selected}**  —  Dataset asli [Rock Paper Scissors (Laurence Moroney)](https://laurencemoroney.com/datasets.html) · [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)'
            )
        elif source == 'Kamera':
            upload = st.camera_input('Ambil foto gestur tangan')
            st.caption('Tips: model ResNet101 dilatih pada dataset berlatar putih/terang polos; latar terang polos memberi prediksi paling akurat.')
        else:
            upload = st.file_uploader('Pilih berkas gambar (JPG, JPEG, PNG, WEBP)',
                                      type=['jpg', 'jpeg', 'png', 'webp'], key='resnet_uploader')
            st.caption('Maks. 10 MB · Maks. 20 megapiksel · Latar terang/putih polos direkomendasikan sesuai data latih Modul 5.')

        if upload is not None and upload.size > 10 * 1024 * 1024:
            st.error('Ukuran berkas melebihi 10 MB.')
            upload = None
        if upload is not None:
            raw_bytes = upload.getvalue()
            img_fp = hashlib.sha256(raw_bytes).hexdigest()
            try:
                image = Image.open(upload)
                if image.width * image.height > 20_000_000:
                    raise ValueError('Resolusi gambar melebihi batas 20 megapiksel.')
                image.load()
                st.markdown(
                    compact_html(f"""
                    <div class="img-meta-bar">
                      <span class="img-meta-chip">{html.escape(upload.name)}</span>
                      <span class="img-meta-chip">{image.width} &times; {image.height} px</span>
                      <span class="img-meta-chip">{html.escape(image.mode)}</span>
                    </div>
                    """),
                    unsafe_allow_html=True,
                )
                st.image(image, use_container_width=True)
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                st.error(f'Gambar tidak dapat diproses: {exc}. Unggah ulang berkas gambar yang valid.')
                image = None
                img_fp = None

        run = st.button(
            'Klasifikasikan gambar',
            type='primary',
            disabled=not available or image is None,
            use_container_width=True,
            key='run_image_btn',
        )

    with right:
        st.markdown(
            '<div class="ws-step-head"><span class="ws-step-num accent">2</span><span class="ws-step-title">Distribusi probabilitas</span><span class="ws-step-sub">Hasil prediksi</span></div>',
            unsafe_allow_html=True,
        )
        if run and image is not None and meta is not None and img_fp is not None:
            try:
                t0 = time.perf_counter()
                with st.spinner('Menjalankan inferensi ResNet101...'):
                    probs = ml.predict_image(image_model(), image, meta)
                elapsed_ms = (time.perf_counter() - t0) * 1000
                st.session_state['image_pred'] = {
                    'fp': img_fp,
                    'probs': probs,
                    'latency_ms': elapsed_ms,
                }
                st.session_state['tested_image'] = 'Berhasil'
            except Exception as exc:
                st.session_state['tested_image'] = 'Gagal'
                st.session_state.pop('image_pred', None)
                st.error(f'Inferensi gagal: {exc}')

        saved = st.session_state.get('image_pred')
        if saved and img_fp is not None and saved.get('fp') == img_fp:
            render_prediction(saved['probs'], title='Hasil ResNet101', latency_ms=saved['latency_ms'])
        elif saved and img_fp is not None:
            render_empty_panel(
                'Gambar telah diperbarui',
                'Hasil sebelumnya tidak dikaitkan dengan gambar baru. Klik Klasifikasikan gambar untuk mencoba kembali.',
                tag='INPUT BERUBAH',
                stale=True,
            )
        else:
            render_empty_panel(
                'Menunggu foto gestur',
                'Pilih foto lalu klik Klasifikasikan gambar.',
            )


# ── PAGE 3: KLASIFIKASI TEKS (BERT) ──────────────────────────────────────────
elif page == 'Text classification':
    available = ready('text')
    meta = ml.metadata('text') if available else None
    eval_html = ''
    if meta:
        eval_html = compact_html(f"""
        <div class="eval-strip">
          <div class="eval-item"><small>Akurasi uji</small><strong>{meta['accuracy']:.2%}</strong></div>
          <div class="eval-item"><small>Macro F1</small><strong>{meta['macro_f1']:.2%}</strong></div>
          <div class="eval-item"><small>Sampel uji</small><strong>{meta['test_size']:,}</strong></div>
          <div class="eval-item"><small>Batas token</small><strong>{meta['max_length']} token</strong></div>
        </div>
        """)

    render_task_header(
        '02 · BERT',
        'Sentimen ulasan',
        'Tulis ulasan produk berbahasa Inggris atau pilih contoh cepat untuk melihat klasifikasi sentimen BERT.',
        'BERT-base-uncased hasil full fine-tuning untuk klasifikasi tiga kelas sentimen ulasan produk berbahasa Inggris (Negative, Neutral, Positive). '
        'Pipeline: lowercase, normalisasi spasi, tokenisasi WordPiece maksimal 128 token (teks melebihi 128 token dipotong otomatis), lalu softmax logits.',
        [('Model', 'BERT-base-uncased'), ('Batas token', '128 WordPiece'), ('Kelas', 'Negative · Neutral · Positive')],
        eval_html=eval_html,
    )

    if 'bert_review_input' not in st.session_state:
        st.session_state['bert_review_input'] = ''

    left, right = st.columns([1.12, 1], gap='large')
    with left:
        st.markdown(
            '<div class="ws-step-head"><span class="ws-step-num">1</span><span class="ws-step-title">Ulasan produk (Bahasa Inggris)</span><span class="ws-step-sub">Masukan</span></div>',
            unsafe_allow_html=True,
        )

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
            'Tulis atau tempel teks ulasan produk berbahasa Inggris',
            height=184,
            max_chars=4000,
            placeholder='Example: The product works reliably and arrived well packaged.',
            key='bert_review_input',
        )
        cleaned_review = review.strip()
        words = len(cleaned_review.split()) if cleaned_review else 0
        max_tok = meta['max_length'] if meta else 128
        st.caption(f'{len(review):,} / 4,000 karakter · {words} kata · diproses maks. {max_tok} token WordPiece')

        if words > 95:
            st.info(
                f'Teks cukup panjang ({words} kata). Pipeline BERT akan memotong otomatis setelah {max_tok} token pertama.'
            )
        if review and not cleaned_review:
            st.warning('Masukan hanya berisi spasi. Tulis minimal satu kata ulasan berbahasa Inggris.')

        run = st.button(
            'Analisis sentimen',
            type='primary',
            disabled=not available or not cleaned_review,
            use_container_width=True,
            key='run_text_btn',
        )

    with right:
        st.markdown(
            '<div class="ws-step-head"><span class="ws-step-num accent">2</span><span class="ws-step-title">Klasifikasi sentimen</span><span class="ws-step-sub">Hasil prediksi</span></div>',
            unsafe_allow_html=True,
        )
        if run and meta is not None and cleaned_review:
            try:
                t0 = time.perf_counter()
                with st.spinner('Menjalankan inferensi BERT...'):
                    probs = ml.predict_text(text_model(), review, meta)
                elapsed_ms = (time.perf_counter() - t0) * 1000
                st.session_state['text_pred'] = {
                    'fp': cleaned_review,
                    'probs': probs,
                    'latency_ms': elapsed_ms,
                }
                st.session_state['tested_text'] = 'Berhasil'
            except Exception as exc:
                st.session_state['tested_text'] = 'Gagal'
                st.session_state.pop('text_pred', None)
                st.error(f'Inferensi gagal: {exc}')

        saved = st.session_state.get('text_pred')
        if saved and cleaned_review and saved.get('fp') == cleaned_review:
            render_prediction(
                saved['probs'],
                title='Hasil BERT · Sentimen',
                latency_ms=saved['latency_ms'],
                semantic_tone=True,
            )
        elif saved and cleaned_review:
            render_empty_panel(
                'Teks ulasan diperbarui',
                'Hasil sebelumnya tidak berlaku untuk teks terbaru. Klik Analisis sentimen untuk menghitung ulang.',
                tag='INPUT BERUBAH',
                stale=True,
            )
        else:
            render_empty_panel(
                'Menunggu teks ulasan',
                'Ketik ulasan produk berbahasa Inggris atau pilih contoh di panel kiri, lalu klik Analisis sentimen.',
            )


# ── PAGE 4: KLASIFIKASI TABULAR (TABNET) ─────────────────────────────────────
elif page == 'Iris':
    st.markdown(
        compact_html("""
        <div class="mltask">
          <small>04 · Regresi logistik</small>
          <h1>Spesies bunga Iris</h1>
          <p>Gunakan contoh atau sesuaikan empat ukuran kelopak dan mahkota dalam sentimeter.</p>
        </div>
        """),
        unsafe_allow_html=True,
    )
    presets = {'Sampel A': (5.1, 3.5, 1.4, 0.2), 'Sampel B': (6.4, 3.2, 4.5, 1.5),
               'Sampel C': (6.3, 3.3, 6.0, 2.5)}
    left, right = st.columns([1, 1], gap='large')
    with left:
        st.markdown(
            '<div class="ws-step-head"><span class="ws-step-num">1</span><span class="ws-step-title">Pengukuran bunga (cm)</span><span class="ws-step-sub">Masukan</span></div>',
            unsafe_allow_html=True,
        )
        choice = st.radio('Contoh pengukuran', list(presets), horizontal=True)
        labels = ['Panjang kelopak', 'Lebar kelopak', 'Panjang mahkota', 'Lebar mahkota']
        values = tuple(st.number_input(label + ' (cm)', min_value=0.1, max_value=20.0,
                        value=v, step=0.1, key=f'iris_{choice}_{n}')
                       for n,(label,v) in enumerate(zip(labels, presets[choice])))
        if st.button('Identifikasi bunga', type='primary', use_container_width=True):
            try:
                st.session_state.iris_pred = (values, iris.predict(values))
                st.session_state['tested_iris'] = 'Berhasil'
            except (OSError, ValueError, KeyError) as exc:
                st.session_state['tested_iris'] = 'Gagal'
                st.session_state.pop('iris_pred', None)
                st.error(f'Periksa data dan berkas Iris. {exc}')
    with right:
        st.markdown(
            '<div class="ws-step-head"><span class="ws-step-num accent">2</span><span class="ws-step-title">Distribusi probabilitas</span><span class="ws-step-sub">Hasil prediksi</span></div>',
            unsafe_allow_html=True,
        )
        saved = st.session_state.get('iris_pred')
        if saved and saved[0] == values:
            render_prediction(saved[1], title='Prediksi spesies')
        elif saved:
            render_empty_panel(
                'Pengukuran diperbarui',
                'Hasil sebelumnya tidak dikaitkan dengan ukuran baru. Klik Identifikasi bunga untuk menghitung ulang.',
                tag='INPUT BERUBAH',
                stale=True,
            )
        else:
            render_empty_panel('Menunggu pengukuran', 'Klik Identifikasi bunga untuk melihat probabilitas tiap spesies.')
    with st.expander('Tentang eksperimen Iris'):
        st.write('StandardScaler menstandarkan empat ukuran sebelum regresi logistik menghitung peluang setosa, versicolor dan virginica. Dashboard Flask menggunakan parameter yang sama.')
        if iris.ARTIFACT.is_file():
            metrics = iris.load()['metrics']
            st.caption(f"Akurasi uji {metrics['accuracy']:.2%} · Macro F1 {metrics['macro_f1']:.3f} · {metrics['test_size']} sampel")

else:
    available = ready('tabular')
    meta = ml.metadata('tabular') if available else None
    eval_html = ''
    if meta:
        metrics_list = meta.get('metrics', [])
        if len(metrics_list) >= 2:
            tl_m, sc_m = metrics_list[0], metrics_list[1]
            acc_diff = (tl_m['accuracy'] - sc_m['accuracy']) * 100
            diff_txt = f'+{acc_diff:.2f}% acc' if acc_diff >= 0 else f'{acc_diff:.2f}% acc'
            eval_html = compact_html(f"""
            <div class="eval-compare">
              <div class="eval-compare-col primary">
                <div class="eval-compare-title">{html.escape(tl_m['model'])}<span>{html.escape(diff_txt)}</span></div>
                <div class="eval-compare-nums">
                  <div><small>Accuracy</small><strong>{tl_m['accuracy']:.2%}</strong></div>
                  <div><small>Macro F1</small><strong>{tl_m['macro_f1']:.2%}</strong></div>
                  <div><small>Weighted F1</small><strong>{tl_m['weighted_f1']:.2%}</strong></div>
                </div>
              </div>
              <div class="eval-compare-col">
                <div class="eval-compare-title">{html.escape(sc_m['model'])}<span>Baseline</span></div>
                <div class="eval-compare-nums">
                  <div><small>Accuracy</small><strong>{sc_m['accuracy']:.2%}</strong></div>
                  <div><small>Macro F1</small><strong>{sc_m['macro_f1']:.2%}</strong></div>
                  <div><small>Weighted F1</small><strong>{sc_m['weighted_f1']:.2%}</strong></div>
                </div>
              </div>
            </div>
            """)

    render_task_header(
        '03 · TabNet',
        'Kategori pendapatan',
        'Isi 12 atribut profil atau pilih preset untuk membandingkan prediksi TabNet Transfer Learning dan From Scratch pada skala yang sama.',
        'TabNet dengan self-supervised pre-training dan supervised fine-tuning pada 98 fitur hasil encoding, dibandingkan langsung terhadap baseline pelatihan dari awal. '
        'Demonstrasi akademik menggunakan profil sintetis/anonim, bukan alat keputusan ekonomi atau pekerjaan.',
        [('Arsitektur', 'TabNet'), ('Fitur ter-encode', '98'), ('Perbandingan', 'Transfer Learning vs From Scratch')],
        eval_html=eval_html,
    )

    if available and meta is not None:
        st.caption('Demonstrasi akademik menggunakan profil sintetis atau anonim, bukan alat pengambilan keputusan ekonomi atau pekerjaan.')

        for f in meta['fields']:
            key = f'tabnet_field_{f["name"]}'
            if key not in st.session_state:
                if f['kind'] == 'number':
                    cast = int if f.get('integer') else float
                    st.session_state[key] = cast(f['default'])
                else:
                    st.session_state[key] = f['default'] if f['default'] in f['options'] else f['options'][0]

        left, right = st.columns([1.26, 1], gap='large')
        with left:
            st.markdown(
                '<div class="ws-step-head"><span class="ws-step-num">1</span><span class="ws-step-title">Profil data tabular (12 atribut)</span><span class="ws-step-sub">Masukan</span></div>',
                unsafe_allow_html=True,
            )

            preset_cols = st.columns(3, gap='small')
            with preset_cols[0]:
                st.button(
                    'Profil Manajerial',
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
                    'Profil Awal Karier',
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
                    'Reset Default',
                    key='preset_reset',
                    on_click=apply_tabular_preset,
                    args=(meta['fields'], {}),
                    use_container_width=True,
                )

            with st.form('income'):
                row = {}
                cols = st.columns(2, gap='medium')
                for i, f in enumerate(meta['fields']):
                    key = f'tabnet_field_{f["name"]}'
                    label = nice_field_label(f['name'])
                    with cols[i % 2]:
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

                run = st.form_submit_button('Prediksi kategori pendapatan', type='primary', use_container_width=True)

        with right:
            st.markdown(
                '<div class="ws-step-head"><span class="ws-step-num accent">2</span><span class="ws-step-title">Perbandingan dua metode</span><span class="ws-step-sub">Hasil prediksi</span></div>',
                unsafe_allow_html=True,
            )
            live_row = {f['name']: st.session_state.get(f'tabnet_field_{f["name"]}', f['default']) for f in meta['fields']}
            live_fp = json.dumps(live_row, sort_keys=True, default=str)

            if run:
                try:
                    t0 = time.perf_counter()
                    with st.spinner('Menjalankan TabNet (Transfer Learning & Baseline)...'):
                        tl, baseline = ml.predict_tabular(tabular_model(), row, meta)
                    elapsed_ms = (time.perf_counter() - t0) * 1000
                    run_fp = json.dumps(row, sort_keys=True, default=str)
                    st.session_state['tabular_pred'] = {
                        'fp': run_fp,
                        'tl': tl,
                        'baseline': baseline,
                        'latency_ms': elapsed_ms,
                    }
                    st.session_state['tested_tabular'] = 'Berhasil'
                except Exception as exc:
                    st.session_state['tested_tabular'] = 'Gagal'
                    st.session_state.pop('tabular_pred', None)
                    st.error(f'Inferensi gagal: {exc}')

            saved = st.session_state.get('tabular_pred')
            if saved and saved.get('fp') == live_fp:
                tl = saved['tl']
                baseline = saved['baseline']
                elapsed_ms = saved['latency_ms']

                blocks = []
                if baseline is not None:
                    tl_top = max(tl, key=tl.get)
                    bs_top = max(baseline, key=baseline.get)
                    if tl_top == bs_top:
                        blocks.append(
                            f'<div class="agree-banner">Kedua metode sepakat memprediksi kategori <strong>{html.escape(tl_top)}</strong> untuk profil ini.</div>'
                        )
                    else:
                        blocks.append(
                            f'<div class="agree-banner diff">Hasil berbeda untuk profil ini: Transfer Learning ({html.escape(tl_top)}) vs From Scratch ({html.escape(bs_top)}).</div>'
                        )

                same_scale = ['≤ 50K', '> 50K']
                blocks.append(
                    build_prediction_html(
                        tl,
                        title='TabNet · Transfer Learning',
                        latency_ms=elapsed_ms,
                        fixed_order=same_scale,
                    )
                )
                if baseline is not None:
                    blocks.append(
                        build_prediction_html(
                            baseline,
                            title='TabNet · From Scratch (Baseline)',
                            latency_ms=elapsed_ms,
                            fixed_order=same_scale,
                        )
                    )
                else:
                    blocks.append(compact_html("""
                    <div class="empty-panel">
                      <div class="empty-tag">OPSIONAL</div>
                      <h4>Baseline tidak tersedia</h4>
                      <p>Berkas tabnet_scratch.zip belum ditempatkan di folder models/.</p>
                    </div>
                    """))
                st.markdown(''.join(blocks), unsafe_allow_html=True)
            elif saved:
                render_empty_panel(
                    'Profil diubah sejak pengiriman terakhir',
                    'Hasil pengiriman terakhir disembunyikan agar tidak tertukar dengan edit terbaru. Klik Prediksi kategori pendapatan untuk menghitung ulang.',
                    tag='PERLU DIKIRIM ULANG',
                    stale=True,
                )
            else:
                render_empty_panel(
                    'Menunggu profil data',
                    'Pilih preset atau isi atribut di panel kiri, lalu klik Prediksi kategori pendapatan.',
                )
    else:
        st.caption('Formulir akan dibentuk otomatis dari skema fitur setelah berkas tabular tersedia.')


# ── System Diagnostics & Footer ──────────────────────────────────────────────
st.markdown('<div style="height:18px"></div>', unsafe_allow_html=True)
with st.expander('Diagnostik dan status model'):
    diag_cols = st.columns(4, gap='medium')
    for col, (key, name) in zip(diag_cols, [('image', 'ResNet101'), ('text', 'BERT-base'), ('tabular', 'TabNet'), ('iris', 'Iris')]):
        info = model_statuses[key]
        status_cls = 'status-text yes' if st.session_state.get('tested_' + key) == 'Berhasil' else 'status-text'
        state_txt = st.session_state.get('tested_' + key, 'Belum diuji') if info['ready'] else ('Pointer LFS' if info['lfs_pointers'] else 'Belum tersedia')
        with col:
            st.markdown(
                compact_html(f"""
                <div class="diag-card">
                  <div class="diag-title">
                    <span>{html.escape(name)}</span>
                    <span class="{status_cls}">{state_txt}</span>
                  </div>
                  <div class="diag-meta">Ukuran: {format_bytes(info['total_bytes'])} &middot; Berkas: {len(info['files'])}</div>
                </div>
                """),
                unsafe_allow_html=True,
            )
    st.markdown('<div style="height:10px"></div>', unsafe_allow_html=True)
    if st.button('Muat ulang cache model', key='reload_models'):
        st.cache_resource.clear()
        st.rerun()

st.markdown(
    compact_html("""
    <div class="studio-footer">
      <span>ML Studio &middot; Praktikum Machine Learning &middot; Informatika UMM</span>
      <span>Modul 05 &amp; 06 &middot; Transfer Learning &amp; Web Deployment</span>
    </div>
    """),
    unsafe_allow_html=True,
)
