"""Prepare Modul 6 ML Studio model artifacts in Google Colab.
Run in a Colab runtime with Drive mounted, from a clone of this repository.
This script does not train or upload models. It validates and stages files.
"""
from pathlib import Path
import json
import shutil
import csv
import joblib

SOURCE = Path("/content/drive/MyDrive/Modul6_ML_Studio/deployment_artifacts")
DEST = Path(__file__).resolve().parent / "models"


def read_json(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def copy(source, target):
    if not source.exists():
        raise FileNotFoundError(f"Required model artifact missing: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        shutil.copytree(source, target, dirs_exist_ok=True)
    else:
        shutil.copy2(source, target)
    print("Staged:", target)


def metrics_summary(path):
    data = read_json(path)
    return {
        "accuracy": float(data["accuracy"]),
        "macro_f1": float(data["macro_f1"]),
        "test_size": int(data.get("test_size", data.get("test_count", 0))),
    }


def prepare_image():
    src = SOURCE / "image"
    copy(src / "resnet101_final.keras", DEST / "resnet101.keras")
    cfg = read_json(src / "config.json")
    labels = read_json(src / "labels.json")
    if isinstance(labels, dict):
        classes = labels.get("classes", labels.get("class_names"))
    else:
        classes = labels
    if not classes:
        raise ValueError("Image label order is missing")
    meta = {
        **metrics_summary(src / "metrics.json"),
        "classes": classes,
        "image_size": cfg.get("image_size", [224, 224]),
    }
    if isinstance(meta["image_size"], int):
        meta["image_size"] = [meta["image_size"]] * 2
    (DEST / "image.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def prepare_text():
    src = SOURCE / "text"
    copy(src / "bert_model", DEST / "bert_model")
    cfg = read_json(src / "config_deployment.json")
    class_names = read_json(src / "metrics.json").get("class_names")
    if not class_names:
        mapping = cfg["id2label"]
        class_names = [mapping[str(i)] for i in range(len(mapping))]
    meta = {
        **metrics_summary(src / "metrics.json"),
        "classes": class_names,
        "max_length": int(cfg.get("max_length", 128)),
    }
    (DEST / "text.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def get_categories(transformer):
    if hasattr(transformer, "categories_"):
        return transformer.categories_
    if hasattr(transformer, "named_steps"):
        for step in transformer.named_steps.values():
            if hasattr(step, "categories_"):
                return step.categories_
    return None


def prepare_tabular():
    src = SOURCE / "tabular"
    copy(src / "tabnet_transfer.zip", DEST / "tabnet_model.zip")
    if (src / "tabnet_scratch.zip").exists():
        copy(src / "tabnet_scratch.zip", DEST / "tabnet_scratch.zip")
    copy(src / "preprocessor.joblib", DEST / "preprocessor.pkl")
    cfg = read_json(src / "config.json")
    try:
        prep = joblib.load(DEST / "preprocessor.pkl")
    except (KeyboardInterrupt, Exception) as exc:
        raise RuntimeError(
            "Gagal memuat preprocessor TabNet. Pastikan instalasi dependensi sudah selesai, "
            "restart runtime Colab bila diminta, lalu jalankan ulang script. "
            "Gunakan versi Python/scikit-learn yang kompatibel dengan saat ekspor; "
            "jangan train ulang model hanya karena masalah joblib."
        ) from exc
    columns = cfg["input_columns"]
    numeric = set(cfg["numeric_columns"])
    category_options = {}
    if not hasattr(prep, "transformers_"):
        raise ValueError("Preprocessor must be a fitted ColumnTransformer")
    for _, transformer, selected in prep.transformers_:
        if transformer == "drop" or transformer == "passthrough":
            continue
        cats = get_categories(transformer)
        if cats is not None:
            for col, choices in zip(selected, cats):
                category_options[col] = [str(x) for x in choices if str(x) not in ("nan", "None")]
    fields = []
    for name in columns:
        if name in numeric:
            defaults = {"age": 35, "fnlwgt": 180000, "educational-num": 10,
                        "capital-gain": 0, "capital-loss": 0, "hours-per-week": 40}
            lohi = {"age": (0, 100), "fnlwgt": (0, 2000000),
                    "educational-num": (0, 20), "capital-gain": (0, 100000),
                    "capital-loss": (0, 10000), "hours-per-week": (0, 100)}
            low, high = lohi.get(name, (0, 1000000))
            fields.append({"name": name, "kind": "number", "integer": True,
                           "min": low, "max": high, "default": defaults.get(name, 0)})
        else:
            choices = category_options.get(name)
            if not choices:
                raise ValueError(f"Cannot derive categories for {name}; check preprocessing")
            fields.append({"name": name, "kind": "category", "options": choices,
                           "default": choices[0]})
    with (src / "metrics.csv").open(encoding="utf-8") as f:
        metric_rows = list(csv.DictReader(f))
    metrics = [{"model": r["model"], "accuracy": float(r["accuracy"]),
                "macro_f1": float(r["macro_f1"]),
                "weighted_f1": float(r["weighted_f1"])} for r in metric_rows]
    meta = {"fields": fields, "metrics": metrics,
            "test_size": 0, "encoded_features": int(cfg["transformed_feature_count"])}
    (DEST / "tabular.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("NOTE: tabular test_size is unknown and set to 0; verify before reporting.")


if __name__ == "__main__":
    if not SOURCE.exists():
        raise FileNotFoundError(f"Mount Google Drive; missing {SOURCE}")
    DEST.mkdir(exist_ok=True)
    prepare_image()
    prepare_text()
    prepare_tabular()
    print("\nModels staged. Validate locally and review metadata before publishing.")
    print("Large files require Git LFS; do not use normal Git for .keras/.safetensors/.bin.")
