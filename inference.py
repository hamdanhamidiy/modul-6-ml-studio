from pathlib import Path
import json
import re
import os
import numpy as np

ROOT = Path(os.environ.get('ML_MODEL_DIR', Path(__file__).parent / 'models'))
REQUIRED = {
    'image': ['image.json', 'resnet101.keras'],
    'text': ['text.json', 'bert_model/config.json', 'bert_model/model.safetensors', 'bert_model/tokenizer_config.json'],
    'tabular': ['tabular.json', 'tabnet_model.zip', 'preprocessor.pkl'],
}

def missing(kind):
    return [name for name in REQUIRED[kind] if not (ROOT / name).is_file()]

def metadata(kind):
    with (ROOT / f'{kind}.json').open(encoding='utf-8') as f:
        return json.load(f)

def load_image():
    import tensorflow as tf
    @tf.keras.utils.register_keras_serializable(package='Modul6')
    class ResNetPreprocess(tf.keras.layers.Layer):
        def call(self, inputs):
            return tf.keras.applications.resnet.preprocess_input(inputs)
        def get_config(self):
            return super().get_config()
    return tf.keras.models.load_model(
        ROOT / 'resnet101.keras',
        custom_objects={'ResNetPreprocess': ResNetPreprocess, 'Modul6>ResNetPreprocess': ResNetPreprocess},
        compile=False,
    )

def predict_image(model, image, meta):
    import tensorflow as tf
    from PIL import ImageOps
    rgb = np.asarray(ImageOps.exif_transpose(image).convert('RGB'), dtype=np.float32)
    x = tf.image.resize(rgb, meta['image_size'], method='bilinear')[None, ...]
    # Preprocessing sudah menjadi bagian layer model yang diekspor.
    # Jangan memanggil preprocess_input lagi di sini.
    probs = model(x, training=False).numpy()[0]
    return dict(zip(meta['classes'], map(float, probs)))

def load_text():
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    folder = ROOT / 'bert_model'
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(folder, local_files_only=True)
    model.eval()
    return tokenizer, model

def predict_text(resources, review, meta):
    import torch
    tokenizer, model = resources
    text = re.sub(r'\s+', ' ', review.lower()).strip()
    if not text:
        raise ValueError('Masukkan teks ulasan yang tidak kosong.')
    tokens = tokenizer(text, truncation=True, max_length=meta['max_length'], return_tensors='pt')
    with torch.inference_mode():
        scores = model(**tokens).logits.softmax(dim=-1)[0].cpu().numpy()
    return dict(zip(meta['classes'], map(float, scores)))

def load_tabular():
    import joblib
    from pytorch_tabnet.tab_model import TabNetClassifier
    model = TabNetClassifier(device_name='cpu')
    model.load_model(str(ROOT / 'tabnet_model.zip'))
    baseline = None
    if (ROOT / 'tabnet_scratch.zip').is_file():
        baseline = TabNetClassifier(device_name='cpu')
        baseline.load_model(str(ROOT / 'tabnet_scratch.zip'))
    return joblib.load(ROOT / 'preprocessor.pkl'), model, baseline

def predict_tabular(resources, row, meta):
    import pandas as pd
    prep, model, baseline = resources
    frame = pd.DataFrame([row], columns=[f['name'] for f in meta['fields']])
    values = prep.transform(frame).astype(np.float32)
    def score(m):
        probs = m.predict_proba(values)[0]
        return {('≤ 50K' if int(c) == 0 else '> 50K'): float(p) for c,p in zip(m.classes_, probs)}
    return score(model), score(baseline) if baseline is not None else None
