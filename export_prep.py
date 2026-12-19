"""Run only with the trusted training artifact and scikit-learn 1.6.1."""
import joblib
import json
from pathlib import Path

if __name__ == '__main__':
    root = Path(__file__).resolve().parent / 'models'
    prep = joblib.load(root / 'preprocessor.pkl')
    (_, num, numeric), (_, cat, categorical) = prep.transformers_
    config = dict(numeric=numeric, categorical=categorical,
                  means=num['scale'].mean_.tolist(), scales=num['scale'].scale_.tolist(),
                  medians=num['impute'].statistics_.tolist(),
                  modes=cat['impute'].statistics_.tolist(),
                  categories=[a.tolist() for a in cat['encode'].categories_])
    (root / 'tabnet_transform.json').write_text(json.dumps(config, indent=2)+'\n', encoding='utf-8')
