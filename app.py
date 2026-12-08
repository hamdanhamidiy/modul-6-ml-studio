import streamlit as st
import pandas as pd
from PIL import Image, UnidentifiedImageError
import inference as ml
from pathlib import Path
import json
import streamlit.components.v1 as components

st.set_page_config(page_title='ML Studio | Modul 06', layout='wide', initial_sidebar_state='collapsed')
ASSETS = Path(__file__).parent / 'assets'
st.markdown('<style>' + (ASSETS / 'studio.css').read_text(encoding='utf-8') + '</style>', unsafe_allow_html=True)
components.html((ASSETS / 'motion_runtime.html').read_text(encoding='utf-8'), height=0, scrolling=False)

@st.cache_resource(show_spinner=False)
def image_model():
    return ml.load_image()

@st.cache_resource(show_spinner=False)
def text_model():
    return ml.load_text()

@st.cache_resource(show_spinner=False)
def tabular_model():
    return ml.load_tabular()

def hero(index, title, desc):
    mode = {'00':'overview', '01':'image', '02':'text', '03':'tabular'}.get(index[:2], 'overview')
    headings = {'overview':'Transfer learning.<br><em>Model deployment.</em>', 'image':'Image<br><em>classification.</em>', 'text':'Sentiment<br><em>classification.</em>', 'tabular':'Tabular<br><em>classification.</em>'}
    left, right = st.columns([1.08, 1], gap='large', vertical_alignment='center')
    with left:
        st.markdown(f'<div class="hero ms-in"><div class="kicker">{index}</div><h1>{headings[mode]}</h1><p>{desc}</p><div class="herofoot">TRANSFER LEARNING / WEB DEPLOYMENT</div></div>', unsafe_allow_html=True)
    with right:
        components.html((ASSETS / 'motion.html').read_text(encoding='utf-8').replace('__MODE__', json.dumps(mode)), height=284, scrolling=False)

def model_art(kind):
    if kind == 'image':
        return '<svg viewBox="0 0 240 100" aria-hidden="true"><g fill="none" stroke="#2447de" stroke-width="1.2"><rect x="42" y="17" width="66" height="66" rx="5"/><rect x="84" y="24" width="66" height="56" rx="5"/><rect x="128" y="32" width="66" height="42" rx="5"/></g><g fill="#2447de" opacity=".65">' + ''.join(f'<rect x="{50+x*12}" y="{25+y*12}" width="9" height="9" opacity="{.25+((x+y)%4)*.2}"/>' for x in range(4) for y in range(4)) + '</g></svg>'
    if kind == 'text':
        return '<svg viewBox="0 0 240 100" aria-hidden="true"><g fill="#2447de" opacity=".14"><rect x="22" y="18" width="42" height="18" rx="3"/><rect x="72" y="18" width="42" height="18" rx="3"/><rect x="122" y="18" width="42" height="18" rx="3"/><rect x="172" y="18" width="42" height="18" rx="3"/></g><g stroke="#2447de" opacity=".65" fill="none"><path d="M43 36Q43 65 93 75M93 36Q93 65 193 75M143 36Q143 65 43 75M193 36Q193 65 143 75"/></g><g fill="#2447de">'+''.join(f'<circle cx="{43+i*50}" cy="75" r="4"/>' for i in range(4))+'</g></svg>'
    return '<svg viewBox="0 0 240 100" aria-hidden="true"><g fill="#2447de">'+''.join(f'<rect x="{24+x*15}" y="{19+y*15}" width="12" height="12" rx="2" opacity="{.18+((x+y)%4)*.2}"/>' for x in range(4) for y in range(4))+'</g><g fill="none" stroke="#2447de" opacity=".7"><path d="M86 50H112L132 25M112 50L132 50M112 50L132 75"/><rect x="132" y="18" width="60" height="14" rx="3"/><rect x="132" y="43" width="60" height="14" rx="3"/><rect x="132" y="68" width="60" height="14" rx="3"/></g></svg>'

def go(page):
    st.session_state['studio_page'] = page

def ready(kind):
    missing = ml.missing(kind)
    if missing:
        st.warning('Model belum tersedia. Ekspor model terlatih dari notebook Modul 5 terlebih dahulu.')
        with st.expander('File yang masih dibutuhkan', expanded=True):
            st.code('\n'.join(missing), language='text')
            st.caption('Ekstrak ZIP hasil export ke folder models/, lalu muat ulang aplikasi.')
        return False
    return True

def model_metrics(meta):
    a,b,c = st.columns(3)
    a.metric('Test accuracy', f"{meta['accuracy']:.2%}")
    b.metric('Macro F1', f"{meta['macro_f1']:.2%}")
    c.metric('Test samples', f"{meta['test_size']:,}")

def result(probs, title='Hasil prediksi'):
    st.subheader(title)
    label = max(probs, key=probs.get)
    st.metric('Kelas prediksi', label.title(), delta=None)
    st.caption('Skor probabilitas keluaran model, bukan jaminan kebenaran.')
    for k,v in sorted(probs.items(), key=lambda item:item[1], reverse=True):
        st.write(f'{k.title()} · {v:.2%}')
        st.progress(float(min(max(v,0),1)))

PAGES = ['Overview', 'Image classification', 'Text classification', 'Tabular classification']
NAV_LABELS = {'Overview':'Overview', 'Image classification':'Image', 'Text classification':'Text', 'Tabular classification':'Tabular'}
with st.container(key='topnav'):
    brand_col, nav_col = st.columns([1, 2], gap='small', vertical_alignment='center')
    with brand_col:
        st.markdown('<div class="brand"><div class="brandmark">M/</div><div class="brandname">ML Studio<small>INFORMATICS LAB · UMM</small></div></div>', unsafe_allow_html=True)
    with nav_col:
        page = st.radio('Navigasi halaman', PAGES, format_func=NAV_LABELS.get, horizontal=True, label_visibility='collapsed', key='studio_page')
st.markdown('<div class="page-meta"><span>Machine Learning / Modul 05–06</span><span>Praktikum Informatika</span></div>', unsafe_allow_html=True)

if page == 'Overview':
    hero('Modul 05–06 / Overview','Transfer learning & model deployment','Dashboard praktikum Machine Learning: integrasi ResNet101, BERT, dan TabNet hasil Assignment Modul 5 ke aplikasi web Modul 6.')
    st.markdown('<div class="section-label">01 / ASSIGNMENT MODUL 5</div>', unsafe_allow_html=True)
    st.subheader('Model klasifikasi')
    cols = st.columns(3, gap='medium')
    entries = [('01','ResNet101','Image classification · Batu, gunting, kertas','image','Image classification'),('02','BERT','Text classification · Sentimen ulasan produk','text','Text classification'),('03','TabNet','Tabular classification · Kategori pendapatan','tabular','Tabular classification')]
    for col,(num,name,desc,key,destination) in zip(cols,entries):
        with col:
            ok = not ml.missing(key)
            state = 'File model tersedia' if ok else 'Menunggu ekspor model'
            status_class = 'yes' if ok else ''
            st.markdown(f'<div class="tile ms-in"><div class="index"><span>MODEL / {num}</span><span>↗</span></div><div class="art">{model_art(key)}</div><h3>{name}</h3><p>{desc}</p><span class="status {status_class}">{state}</span></div>', unsafe_allow_html=True)
            st.button('Buka assignment →', key='open_'+key, on_click=go, args=(destination,), use_container_width=True)
    st.markdown('<div class="section-label">02 / MODUL 6 · WEB MODEL DEPLOYMENT</div>', unsafe_allow_html=True)
    st.subheader('Deployment workflow')
    st.markdown('<div class="workflow"><div><small>01 /</small><b>Input</b><span>Gambar, teks, atau tabel</span></div><div><small>02 /</small><b>Preprocess</b><span>Format sesuai training</span></div><div><small>03 /</small><b>Inference</b><span>Bobot model terlatih</span></div><div><small>04 /</small><b>Prediction</b><span>Kelas dan probabilitas</span></div></div>', unsafe_allow_html=True)
    st.caption('Prediksi tidak disimulasikan. Artefak model terlatih diperlukan untuk menjalankan inference. Extra model Iris / Flask tersedia sebagai aplikasi terpisah di folder extra_model.')

elif page == 'Image classification':
    hero('01 / Assignment 1 · ResNet101','Rock. Paper. Scissors.','ResNet101 dengan backbone ImageNet yang dibekukan dan classifier tiga kelas hasil training Modul 5.')
    available = ready('image')
    if available:
        meta = ml.metadata('image'); model_metrics(meta)
    left,right = st.columns([1.15,1],gap='large')
    with left:
        st.subheader('Input image')
        upload = st.file_uploader('Unggah gambar tangan', type=['jpg','jpeg','png','webp'])
        image = None
        if upload:
            try:
                image = Image.open(upload)
                if image.width * image.height > 20_000_000: raise ValueError('Resolusi gambar terlalu besar.')
                image.load()
                st.image(image, width=320)
            except (UnidentifiedImageError,OSError,ValueError) as exc:
                st.error(f'Gambar tidak dapat dibaca: {exc}'); image=None
        run = st.button('Classify image',type='primary',disabled=not available or image is None)
    with right:
        if run:
            try:
                with st.spinner('Menjalankan ResNet101...'):
                    result(ml.predict_image(image_model(),image,meta))
            except Exception as exc: st.error(f'Inference gagal: {exc}')
        else:
            st.subheader('Prediction'); st.caption('Hasil akan muncul setelah gambar diklasifikasikan.')
        st.divider(); st.caption('RGB · Resize 224 × 224 · ResNet preprocessing · Augmentasi nonaktif saat inference.')

elif page == 'Text classification':
    hero('02 / Assignment 2 · BERT','Sentiment classification.','BERT-base-uncased hasil full fine-tuning untuk tiga kelas sentimen ulasan berbahasa Inggris.')
    available=ready('text')
    if available:
        meta=ml.metadata('text'); model_metrics(meta)
    left,right=st.columns([1.15,1],gap='large')
    with left:
        st.subheader('Product review')
        review=st.text_area('Teks ulasan bahasa Inggris',height=200,max_chars=4000,placeholder='The product works well and arrived on time.')
        run=st.button('Analyze sentiment',type='primary',disabled=not available or not review.strip())
    with right:
        if run:
            try:
                with st.spinner('Menjalankan BERT...'):
                    result(ml.predict_text(text_model(),review,meta))
            except Exception as exc: st.error(f'Inference gagal: {exc}')
        else:
            st.subheader('Prediction'); st.caption('Negative / Neutral / Positive')
        st.divider(); st.caption('Normalisasi whitespace · Lowercase · Tokenizer asli · Maksimum 128 token.')

else:
    hero('03 / Assignment 3 · TabNet','Income classification.','TabNet dengan self-supervised pre-training dan supervised fine-tuning, dibandingkan dengan model from scratch.')
    available=ready('tabular')
    st.caption('Demonstrasi akademik menggunakan data sintetis atau contoh anonim, bukan alat pengambilan keputusan ekonomi atau pekerjaan.')
    if available:
        meta=ml.metadata('tabular')
        st.dataframe(pd.DataFrame(meta['metrics']).set_index('model').style.format('{:.2%}'),use_container_width=True)
        st.caption(f"Test samples: {meta['test_size']:,} · Encoded features: {meta['encoded_features']}")
        with st.form('income'):
            st.subheader('Input features')
            row={}; cols=st.columns(3)
            for i,f in enumerate(meta['fields']):
                with cols[i%3]:
                    if f['kind']=='number':
                        cast=int if f['integer'] else float
                        row[f['name']]=st.number_input(f['name'],min_value=cast(f['min']),max_value=cast(f['max']),value=cast(f['default']),step=cast(1) if f['integer'] else .1)
                    else:
                        row[f['name']]=st.selectbox(f['name'],f['options'],index=f['options'].index(f['default']) if f['default'] in f['options'] else 0)
            run=st.form_submit_button('Predict income category',type='primary')
        if run:
            try:
                with st.spinner('Menjalankan TabNet...'):
                    tl,baseline=ml.predict_tabular(tabular_model(),row,meta)
                a,b=st.columns(2)
                with a: result(tl,'Transfer learning')
                with b:
                    if baseline: result(baseline,'From scratch')
                    else: st.caption('Model pembanding belum tersedia.')
            except Exception as exc: st.error(f'Inference gagal: {exc}')
    else:
        st.caption('Form akan dibuat dari skema fitur yang diekspor dari data training, bukan berdasarkan tebakan.')

st.divider()
with st.expander('Status model & konfigurasi'):
    status_cols = st.columns(3)
    for col, (key, name) in zip(status_cols, [('image','ResNet101'), ('text','BERT'), ('tabular','TabNet')]):
        with col:
            st.write(name)
            st.caption('File tersedia' if not ml.missing(key) else 'Belum diekspor')
    if st.button('Muat ulang model', key='reload_models'):
        st.cache_resource.clear()
        st.rerun()
st.caption('ML Studio · Praktikum Machine Learning · Informatika UMM · Modul 5 & 6')
