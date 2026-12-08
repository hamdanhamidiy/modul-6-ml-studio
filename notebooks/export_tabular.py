from pathlib import Path
import json, shutil, joblib, sklearn

out = Path('/content/module6_tabular')
out.mkdir(exist_ok=True)
clf_tl.save_model(str(out / 'tabnet_model'))
clf_scratch.save_model(str(out / 'tabnet_scratch'))
joblib.dump(prep, out / 'preprocessor.pkl')
encoder = prep.named_transformers_['cat'].named_steps['encode']
fields = []
for col in X_tr.columns:
    if col in num_cols:
        values = X_tr[col].dropna()
        fields.append(dict(name=col, kind='number', default=float(values.median()) if len(values) else 0.0, min=float(values.min()) if len(values) else 0.0, max=float(values.max()) if len(values) else 1.0, integer=bool(pd.api.types.is_integer_dtype(X_tr[col]))))
    else:
        categories = [str(v) for v in encoder.categories_[cat_cols.index(col)] if pd.notna(v)]
        mode = X_tr[col].mode()
        fields.append(dict(name=col, kind='category', options=categories, default=str(mode.iloc[0]) if len(mode) else categories[0]))
meta = dict(fields=fields, classes=[int(v) for v in clf_tl.classes_], metrics=metrics_df.to_dict('records'), test_size=int(len(Y_test)), encoded_features=int(A_tr.shape[1]), sklearn_version=sklearn.__version__)
(out / 'tabular.json').write_text(json.dumps(meta, indent=2))
archive = shutil.make_archive('/content/module6_tabular', 'zip', out)
from google.colab import files
files.download(archive)
