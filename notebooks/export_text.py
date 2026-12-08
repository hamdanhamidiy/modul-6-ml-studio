from pathlib import Path
import json, shutil, transformers

out = Path('/content/module6_text')
(out / 'bert_model').mkdir(parents=True, exist_ok=True)
model.eval()
model.save_pretrained(out / 'bert_model', safe_serialization=True)
tokenizer.save_pretrained(out / 'bert_model')
meta = dict(model_name=MODEL_NAME, classes=list(label_names), max_length=MAX_LENGTH, accuracy=float(test_acc), macro_f1=float(report['macro avg']['f1-score']), test_size=int(len(y_true)), transformers_version=transformers.__version__)
(out / 'text.json').write_text(json.dumps(meta, indent=2))
archive = shutil.make_archive('/content/module6_text', 'zip', out)
from google.colab import files
files.download(archive)
