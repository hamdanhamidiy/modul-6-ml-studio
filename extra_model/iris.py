"""Portable inference for the fitted StandardScaler and multinomial classifier."""
import json
import math
from pathlib import Path

ARTIFACT = Path(__file__).with_name('iris.json')


def load():
    return json.loads(ARTIFACT.read_text(encoding='utf-8'))


def predict(values):
    if len(values) != 4 or any(not math.isfinite(x) or not 0 < x <= 20 for x in values):
        raise ValueError('Isi empat ukuran lebih dari 0 hingga 20 cm.')
    m = load()
    x = [(v-u)/s for v, u, s in zip(values, m['mean'], m['scale'])]
    scores = [b + sum(a*w for a, w in zip(x, row))
              for row, b in zip(m['weights'], m['bias'])]
    exp = [math.exp(z-max(scores)) for z in scores]
    return {k: v/sum(exp) for k, v in zip(m['classes'], exp)}
