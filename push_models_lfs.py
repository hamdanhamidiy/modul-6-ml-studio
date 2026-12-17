"""Upload validated ML Studio artifacts from a mounted Colab runtime to GitHub with Git LFS.

Run from /content/modul-6-ml-studio, after prepare_models_from_drive.py.
Do NOT paste tokens into this file or commit them.
"""
from pathlib import Path
import getpass
import os
import subprocess
import tempfile
import stat

ROOT = Path(__file__).resolve().parent
NEEDED = [
    "models/resnet101.keras",
    "models/image.json",
    "models/bert_model/config.json",
    "models/bert_model/model.safetensors",
    "models/bert_model/tokenizer_config.json",
    "models/text.json",
    "models/tabnet_model.zip",
    "models/preprocessor.pkl",
    "models/tabular.json",
]

def git(*args, env=None):
    return subprocess.run(["git", *args], cwd=ROOT, env=env, check=True)

def main():
    absent = [p for p in NEEDED if not (ROOT / p).is_file()]
    if absent:
        raise FileNotFoundError(f"Artefak belum lengkap: {absent}")
    subprocess.run(["git", "lfs", "version"], check=True)
    git("lfs", "install")
    # This repository already has an .gitattributes file that tracks large model formats.
    git("add", ".gitattributes")
    git("add", "models")
    print("\nBerikut file staged (pastikan tidak ada token atau dataset pribadi):")
    git("diff", "--cached", "--name-only")
    print("\nPastikan quota Git LFS mencukupi. Bobot BERT dan ResNet101 >600 MB.")
    confirmation = input("Ketik PUSH untuk mengunggah artefak ke branch main: ").strip()
    if confirmation != "PUSH":
        print("Dibatalkan. Tidak ada push yang dilakukan.")
        return
    git("config", "user.name", "ML Studio Colab")
    git("config", "user.email", "ml-studio@users.noreply.github.com")
    diff = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ROOT)
    if diff.returncode == 0:
        print("Tidak ada perubahan yang perlu di-commit.")
    elif diff.returncode == 1:
        git("commit", "-m", "Add exported trained models for Streamlit inference")
    else:
        raise RuntimeError("Gagal memeriksa staged changes")
    token = getpass.getpass("GitHub fine-grained PAT (Contents read/write): ").strip()
    if not token:
        raise ValueError("GitHub token kosong")
    with tempfile.TemporaryDirectory(prefix="mlstudio-auth-") as tmp:
        askpass = Path(tmp) / "askpass.sh"
        askpass.write_text(
            '#!/bin/sh\ncase "$1" in *Username*) printf "%s" "x-access-token";; *Password*) printf "%s" "$ML_STUDIO_GH_TOKEN";; esac\n',
            encoding="utf-8",
        )
        askpass.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
        env = dict(os.environ, GIT_ASKPASS=str(askpass),
                   GIT_TERMINAL_PROMPT="0", ML_STUDIO_GH_TOKEN=token)
        try:
            git("push", "origin", "HEAD:main", env=env)
        finally:
            del token
            env.pop("ML_STUDIO_GH_TOKEN", None)
    print("\nPush selesai. Periksa GitHub dan log Streamlit; belum berarti inference live berhasil.")

if __name__ == "__main__":
    main()
