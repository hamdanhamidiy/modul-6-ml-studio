from pathlib import Path
import json
import re
import os
import numpy as np

ROOT = Path(os.environ.get('ML_MODEL_DIR', Path(__file__).parent / 'models'))
REQUIRED = {
    'image': ['image.json', 'resnet101.keras'],
    'text': [
        'text.json',
        'bert_model/config.json',
        'bert_model/model.safetensors',
        'bert_model/tokenizer_config.json',
    ],
    'tabular': ['tabular.json', 'tabnet_model.zip', 'preprocessor.pkl'],
}
LFS_HEADER = b'version https://git-lfs.github.com/spec/v1'


def is_lfs_pointer(path: Path) -> bool:
    """Return True if path is an unpulled Git LFS pointer text file."""
    try:
        if not path.is_file() or path.stat().st_size > 1024:
            return False
        with path.open('rb') as f:
            return f.read(len(LFS_HEADER)) == LFS_HEADER
    except OSError:
        return False


def missing(kind: str) -> list[str]:
    """Return required artifact paths that are absent or unpulled Git LFS pointers."""
    issues = []
    for name in REQUIRED[kind]:
        path = ROOT / name
        if not path.is_file():
            issues.append(name)
        elif is_lfs_pointer(path):
            issues.append(f'{name} (Git LFS pointer — unduh bobot terlebih dahulu)')
    return issues


def artifact_status(kind: str) -> dict:
    """Return detailed readiness metadata for diagnostics and UI badges."""
    files = []
    total_bytes = 0
    absent = []
    pointers = []
    for name in REQUIRED[kind]:
        path = ROOT / name
        if not path.is_file():
            absent.append(name)
            files.append({'name': name, 'state': 'missing', 'bytes': 0})
        elif is_lfs_pointer(path):
            pointers.append(name)
            files.append({'name': name, 'state': 'lfs_pointer', 'bytes': path.stat().st_size})
        else:
            size = path.stat().st_size
            total_bytes += size
            files.append({'name': name, 'state': 'ready', 'bytes': size})
    return {
        'ready': not absent and not pointers,
        'missing': absent,
        'lfs_pointers': pointers,
        'total_bytes': total_bytes,
        'files': files,
    }


def metadata(kind: str) -> dict:
    with (ROOT / f'{kind}.json').open(encoding='utf-8') as f:
        return json.load(f)


def load_image():
    os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError(
            'TensorFlow belum terpasang di environment ini. Jalankan `pip install -r requirements-full.txt`.'
        ) from exc

    @tf.keras.utils.register_keras_serializable(package='Modul6')
    class ResNetPreprocess(tf.keras.layers.Layer):
        def call(self, inputs):
            return tf.keras.applications.resnet.preprocess_input(inputs)

        def get_config(self):
            return super().get_config()

    # Compatibility shim: .keras archives exported on newer Keras (3.13+) include
    # extra default kwargs (e.g. `input_axes`/`output_axes` on Initializers,
    # `renorm*` on BatchNormalization) that Keras <=3.12 rejects.
    import inspect
    import keras

    model_path = ROOT / 'resnet101.keras'
    if is_lfs_pointer(model_path):
        raise RuntimeError(
            'File models/resnet101.keras masih berupa Git LFS pointer. Jalankan `git lfs pull` terlebih dahulu.'
        )

    def _accepted_init_keys(cls):
        keys = set()
        for base in cls.__mro__:
            if base is object:
                continue
            try:
                sig = inspect.signature(base.__init__)
            except (TypeError, ValueError):
                continue
            keys.update(k for k in sig.parameters if k not in ('self', 'args', 'kwargs'))
        keys.update(('input_shape', 'input_dim'))
        return keys

    init_base = keras.initializers.Initializer
    op_base = keras.Operation
    orig_init_fc = init_base.from_config.__func__
    orig_op_fc = op_base.from_config.__func__

    @classmethod
    def _compat_init_fc(cls, config):
        valid = _accepted_init_keys(cls)
        return orig_init_fc(cls, {k: v for k, v in config.items() if k in valid})

    @classmethod
    def _compat_op_fc(cls, config):
        valid = _accepted_init_keys(cls)
        return orig_op_fc(cls, {k: v for k, v in config.items() if k in valid})

    init_base.from_config = _compat_init_fc
    op_base.from_config = _compat_op_fc
    try:
        return tf.keras.models.load_model(
            model_path,
            custom_objects={
                'ResNetPreprocess': ResNetPreprocess,
                'Modul6>ResNetPreprocess': ResNetPreprocess,
            },
            compile=False,
        )
    finally:
        init_base.from_config = classmethod(orig_init_fc)
        op_base.from_config = classmethod(orig_op_fc)


def predict_image(model, image, meta: dict) -> dict[str, float]:
    from PIL import ImageOps

    h, w = meta['image_size']
    resized = ImageOps.exif_transpose(image).convert('RGB').resize((int(w), int(h)), resample=2)
    x = np.asarray(resized, dtype=np.float32)[None, ...]
    # Preprocessing sudah menjadi bagian layer model yang diekspor.
    # Jangan memanggil preprocess_input lagi di sini.
    # model.predict() menjalankan graph inference (training=False) sehingga augmentasi & dropout nonaktif.
    probs = model.predict(x, verbose=0)[0]
    return dict(zip(meta['classes'], map(float, probs)))


def load_text():
    try:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
    except ImportError as exc:
        raise RuntimeError(
            'PyTorch / Transformers belum terpasang di environment ini. Jalankan `pip install -r requirements-full.txt`.'
        ) from exc

    folder = ROOT / 'bert_model'
    if is_lfs_pointer(folder / 'model.safetensors'):
        raise RuntimeError(
            'File models/bert_model/model.safetensors masih berupa Git LFS pointer. Jalankan `git lfs pull` terlebih dahulu.'
        )

    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(folder, local_files_only=True)
    model.eval()
    return tokenizer, model


def predict_text(resources, review: str, meta: dict) -> dict[str, float]:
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
    try:
        import joblib
        from pytorch_tabnet.tab_model import TabNetClassifier
        import sklearn.compose._column_transformer as _ct
    except ImportError as exc:
        raise RuntimeError(
            'PyTorch TabNet / Joblib belum terpasang di environment ini. Jalankan `pip install -r requirements-full.txt`.'
        ) from exc

    # Compatibility shim: preprocessor.pkl exported on scikit-learn 1.6.x references
    # `_RemainderColsList`, which was removed in scikit-learn 1.7+.
    if not hasattr(_ct, '_RemainderColsList'):
        class _RemainderColsList(list):
            pass
        _ct._RemainderColsList = _RemainderColsList

    model = TabNetClassifier(device_name='cpu')
    model.load_model(str(ROOT / 'tabnet_model.zip'))
    baseline = None
    if (ROOT / 'tabnet_scratch.zip').is_file() and not is_lfs_pointer(ROOT / 'tabnet_scratch.zip'):
        baseline = TabNetClassifier(device_name='cpu')
        baseline.load_model(str(ROOT / 'tabnet_scratch.zip'))
    import warnings
    from sklearn.exceptions import InconsistentVersionWarning

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', InconsistentVersionWarning)
        prep = joblib.load(ROOT / 'preprocessor.pkl')
    return prep, model, baseline


def predict_tabular(resources, row: dict, meta: dict):
    import pandas as pd

    prep, model, baseline = resources
    frame = pd.DataFrame([row], columns=[f['name'] for f in meta['fields']])
    values = prep.transform(frame).astype(np.float32)

    def score(m):
        probs = m.predict_proba(values)[0]
        classes = getattr(m, 'classes_', list(range(len(probs))))
        return {('≤ 50K' if int(c) == 0 else '> 50K'): float(p) for c, p in zip(classes, probs)}

    return score(model), score(baseline) if baseline is not None else None
