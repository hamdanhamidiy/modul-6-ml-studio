import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import inference as ml

ROOT = Path(__file__).resolve().parent.parent


def test_all_model_artifacts_ready_and_not_lfs_pointers():
    for kind in ('image', 'text', 'tabular'):
        assert ml.missing(kind) == [], f'Missing or unpulled artifacts for {kind}: {ml.missing(kind)}'
        status = ml.artifact_status(kind)
        assert status['ready'] is True
        assert status['lfs_pointers'] == []
        assert status['total_bytes'] > 1000


def test_resnet101_real_inference_and_modes():
    meta = ml.metadata('image')
    model = ml.load_image()

    # Test RGB, RGBA, and Grayscale inputs
    for mode in ('RGB', 'RGBA', 'L'):
        rng = np.random.default_rng(42)
        arr = rng.integers(0, 255, size=(240, 240, 3), dtype=np.uint8)
        img = Image.fromarray(arr).convert(mode)
        probs = ml.predict_image(model, img, meta)
        assert set(probs.keys()) == set(meta['classes'])
        assert math.isclose(sum(probs.values()), 1.0, rel_tol=1e-3, abs_tol=1e-3)
        assert all(0.0 <= v <= 1.0 for v in probs.values())

    # Test built-in authentic dataset samples classify to their true labels
    for expected in ('rock', 'scissors', 'paper'):
        sample_path = ROOT / 'assets' / 'samples' / f'{expected}.png'
        assert sample_path.is_file(), f'Missing built-in sample: {sample_path}'
        with Image.open(sample_path) as sample_img:
            probs = ml.predict_image(model, sample_img, meta)
        assert max(probs, key=probs.get) == expected, f'Expected {expected}, got {probs}'


def test_bert_real_sentiment_inference():
    meta = ml.metadata('text')
    resources = ml.load_text()

    pos = ml.predict_text(
        resources,
        'I absolutely love this product! Best purchase ever, works amazingly well and highly recommended.',
        meta,
    )
    neu = ml.predict_text(
        resources,
        'The package arrived as scheduled and works fine for basic use.',
        meta,
    )
    neg = ml.predict_text(
        resources,
        'Terrible product. It broke on the first day and support ignored my messages.',
        meta,
    )
    assert set(pos.keys()) == {'negative', 'neutral', 'positive'}
    assert math.isclose(sum(pos.values()), 1.0, rel_tol=1e-3, abs_tol=1e-3)
    assert math.isclose(sum(neu.values()), 1.0, rel_tol=1e-3, abs_tol=1e-3)
    assert math.isclose(sum(neg.values()), 1.0, rel_tol=1e-3, abs_tol=1e-3)
    assert max(pos, key=pos.get) == 'positive'
    assert max(neu, key=neu.get) == 'neutral'
    assert max(neg, key=neg.get) == 'negative'

    with pytest.raises(ValueError):
        ml.predict_text(resources, '   ', meta)


def test_tabnet_real_inference_transfer_and_scratch():
    meta = ml.metadata('tabular')
    resources = ml.load_tabular()

    high_profile = {
        'age': 46, 'workclass': 'Private', 'fnlwgt': 195000,
        'education': 'Masters', 'educational-num': 14,
        'marital-status': 'Married-civ-spouse', 'occupation': 'Exec-managerial',
        'relationship': 'Husband', 'capital-gain': 15024, 'capital-loss': 0,
        'hours-per-week': 50, 'native-country': 'United-States',
    }
    low_profile = {
        'age': 23, 'workclass': 'Private', 'fnlwgt': 160000,
        'education': 'HS-grad', 'educational-num': 9,
        'marital-status': 'Never-married', 'occupation': 'Other-service',
        'relationship': 'Own-child', 'capital-gain': 0, 'capital-loss': 0,
        'hours-per-week': 32, 'native-country': 'United-States',
    }

    tl_hi, bs_hi = ml.predict_tabular(resources, high_profile, meta)
    tl_lo, bs_lo = ml.predict_tabular(resources, low_profile, meta)

    assert bs_hi is not None and bs_lo is not None
    for probs in (tl_hi, bs_hi, tl_lo, bs_lo):
        assert set(probs.keys()) == {'≤ 50K', '> 50K'}
        assert math.isclose(sum(probs.values()), 1.0, rel_tol=1e-3, abs_tol=1e-3)
    assert max(tl_hi, key=tl_hi.get) == '> 50K'
    assert max(tl_lo, key=tl_lo.get) == '≤ 50K'


def test_extra_model_flask_app():
    from extra_model import app as mod

    client = mod.app.test_client()
    r_get = client.get('/')
    assert r_get.status_code == 200
    assert b'Iris species' in r_get.data

    r_post = client.post('/', data={'x0': '5.1', 'x1': '3.5', 'x2': '1.4', 'x3': '0.2'})
    assert r_post.status_code == 200
    assert b'Iris Setosa' in r_post.data

    r_bad = client.post('/', data={'x0': '99', 'x1': '3.5', 'x2': '1.4', 'x3': '0.2'})
    assert r_bad.status_code == 200
    assert b'lebih dari 0 hingga 20 cm' in r_bad.data


def test_streamlit_apptest_navigation_and_inference():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=60)
    at.run()
    assert not at.exception

    # Switch to Image classification page
    at.radio(key='studio_page').set_value('Image classification').run()
    assert not at.exception

    # Switch to Text classification page, click Positive sample, run BERT inference
    at.radio(key='studio_page').set_value('Text classification').run()
    assert not at.exception
    at.button(key='sample_pos').click().run()
    assert not at.exception
    at.button(key='run_text_btn').click().run()
    assert not at.exception
    assert any('Positive' in m.value for m in at.markdown)

    # Switch to Tabular classification page, apply Senior preset, submit form
    at.radio(key='studio_page').set_value('Tabular classification').run()
    assert not at.exception
    at.button(key='preset_high').click().run()
    assert not at.exception
    at.button[3].click().run()  # form submit button
    assert not at.exception
    assert any('TabNet · Transfer Learning' in m.value for m in at.markdown)
