import streamlit as st
import pandas as pd
from PIL import Image, UnidentifiedImageError
import inference as ml

st.set_page_config(page_title='ML Studio | Modul 06', layout='wide', initial_sidebar_state='expanded')
st.markdown('''<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stApp {font-family: 'DM Sans', system-ui, sans-serif;}
.stApp {background:#f7f8fa;color:#172335;}
.block-container {max-width:1120px;padding-top:3rem;padding-bottom:4rem;}
[data-testid="stSidebar"] {background:#edf0f5;border-right:1px solid #dce2eb;}
[data-testid="stSidebar"] .stRadio label {padding:.25rem 0;}
.kicker {font-size:.73rem;font-weight:700;letter-spacing:.14em;color:#526782;text-transform:uppercase;margin-bottom:1rem;}
.hero {padding:2rem 0 1.6rem;border-bottom:1px solid #dce2eb;margin-bottom:1.6rem;}
.hero h1 {font-size:clamp(2rem,5vw,3.6rem);line-height:1.04;letter-spacing:-.055em;color:#172335;margin:0 0 .85rem;}
.hero p {max-width:720px;color:#536377;line-height:1.6;margin:0;font-size:1rem;}
.tile {min-height:145px;border-top:2px solid #2457a7;padding:1rem 0;}
.tile .index {font-size:.78rem;color:#65768d;letter-spacing:.1em;}
.tile h3 {font-size:1.35rem;margin:.5rem 0;letter-spacing:-.035em;color:#172335;}
.tile p {font-size:.9rem;color:#536377;line-height:1.5;}
[data-testid="stMetric"] {border-top:1px solid #dce2eb;padding:1rem 0;}
[data-testid="stMetricValue"] {font-size:2rem;letter-spacing:-.05em;}
[data-testid="stButton"] button,[data-testid="stFormSubmitButton"] button {border-radius:6px;font-weight:600;}
[data-testid="stFileUploaderDropzone"] {border:1px dashed #aab9cb;border-radius:8px;background:#fff;}
.stProgress > div > div > div > div {background:#2457a7;}
footer {visibility:hidden;}
</style>''', unsafe_allow_html=True)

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
    st.markdown(f'<div class="hero"><div class="kicker">ML Studio / {index}</div><h1>{title}</h1><p>{desc}</p></div>', unsafe_allow_html=True)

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

with st.sidebar:
    st.markdown('<div class="kicker">Informatics Laboratory</div>', unsafe_allow_html=True)
    st.title('ML Studio')
    st.caption('UMM · Machine Learning / 06')
    page = st.radio('WORKSPACE', ['Overview','Image classification','Text classification','Tabular classification'], label_visibility='collapsed')
    st.divider()
    st.caption('MODEL AVAILABILITY')
    for key,name in [('image','ResNet101'),('text','BERT'),('tabular','TabNet')]:
        st.write(('● ' if not ml.missing(key) else '○ ') + name)
    st.caption('● File tersedia · ○ Belum diekspor')
    if st.button('Refresh model cache'):
        st.cache_resource.clear()
        st.rerun()
    st.divider()
    st.caption('Academic demonstration · Module 6')

if page == 'Overview':
    hero('00 / Overview','Models, ready for use.','Satu ruang kerja untuk menguji tiga model transfer learning dari Modul 5 dengan input baru melalui web.')
    cols = st.columns(3)
    for col,(num,name,desc,key) in zip(cols,[('01','Image','ResNet101 · Batu, gunting, kertas','image'),('02','Text','BERT · Sentimen ulasan produk','text'),('03','Tabular','TabNet · Kategori pendapatan','tabular')]):
        with col:
            st.markdown(f'<div class="tile"><div class="index">MODEL / {num}</div><h3>{name}</h3><p>{desc}</p></div>',unsafe_allow_html=True)
            st.caption('File model tersedia' if not ml.missing(key) else 'Menunggu ekspor model')
    st.divider()
    st.subheader('Deployment workflow')
    for col,(n,label) in zip(st.columns(4),[('01','Input'),('02','Preprocessing'),('03','Inference'),('04','Prediction')]):
        col.markdown(f'**{n} — {label}**')
    st.info('Pilih model melalui sidebar. Aplikasi tidak menampilkan prediksi simulasi; prediksi hanya tersedia jika artefak model terlatih telah dimuat.')
    st.caption('Extra model: contoh Flask / Iris tersedia sebagai aplikasi terpisah di folder extra_model.')

elif page == 'Image classification':
    hero('01 / Computer vision','Rock. Paper. Scissors.','ResNet101 dengan backbone ImageNet yang dibekukan dan classifier tiga kelas hasil training Modul 5.')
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
    hero('02 / Natural language','Understand sentiment.','BERT-base-uncased hasil full fine-tuning untuk tiga kelas sentimen ulasan berbahasa Inggris.')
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
    hero('03 / Structured data','Income classification.','TabNet dengan self-supervised pre-training dan supervised fine-tuning, dibandingkan dengan model from scratch.')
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
st.caption('ML Studio / 2026 · Machine Learning Praktikum · Modul 6')
