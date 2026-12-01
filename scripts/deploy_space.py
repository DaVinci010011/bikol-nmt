"""
scripts/deploy_space.py - publish a free public Gradio demo on Hugging Face Spaces.

1. uploads the int8 model (outputs/ct2-bikol-int8) to the model repo  <user>/bikol-nmt-ct2-int8
2. builds a small Space (Gradio app + bikol_config.py + bikol_translator.py + gradio_ui.py)
3. uploads it to the Space  <user>/bikol-nmt-demo  -> https://huggingface.co/spaces/<user>/bikol-nmt-demo

Run after export_model.py, logged in with a WRITE token (huggingface-cli login / notebook_login):
  python scripts/deploy_space.py --user GeekJabberwocky
  python scripts/deploy_space.py --user GeekJabberwocky --dry_run     # only build space_build/ locally
"""
import argparse
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SPACE_APP = '''"""Hugging Face Space: Catanduanes Bikol Translator (Gradio). Model: {model_repo}"""
import os
import sqlite3
import time
from datetime import datetime, timezone

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
from huggingface_hub import snapshot_download

import bikol_config as C
from bikol_translator import Translator
from gradio_ui import build_demo

MODEL_DIR = snapshot_download("{model_repo}")
translator = Translator("ct2", ct2_dir=MODEL_DIR)
DB = "feedback.db"
with sqlite3.connect(DB) as db:
    db.execute("CREATE TABLE IF NOT EXISTS feedback (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, source_lang TEXT, "
               "target_lang TEXT, source_text TEXT, translated_text TEXT, suggested_translation TEXT, comment TEXT, confidence_score REAL)")


def translate(text, src, tgt):
    text = (text or "").strip()
    if not text:
        raise ValueError("Please type a sentence.")
    if len(text) > 500:
        raise ValueError("Text is too long (max 500 characters).")
    if src == tgt:
        raise ValueError("Please choose two different languages.")
    t0 = time.perf_counter()
    out = translator.translate([text], src, tgt, batch_size=1)[0]
    return {{"status": "success", "translated_text": out["text"], "confidence_score": round(out["confidence"], 2),
            "inference_latency_ms": int(round((time.perf_counter() - t0) * 1000))}}


def feedback(d):
    with sqlite3.connect(DB) as db:
        cur = db.execute("INSERT INTO feedback (created_at, source_lang, target_lang, source_text, translated_text, "
                         "suggested_translation, comment, confidence_score) VALUES (?,?,?,?,?,?,?,?)",
                         (datetime.now(timezone.utc).isoformat(), d["source_lang"], d["target_lang"], d["source_text"],
                          d["translated_text"], d.get("suggested_translation"), d.get("comment"), d.get("confidence_score")))
        return cur.lastrowid


demo = build_demo(translate, feedback)
if __name__ == "__main__":
    demo.launch()
'''

SPACE_README = """---
title: Catanduanes Bikol Translator
emoji: 🌊
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
pinned: false
---

# Catanduanes Bikol Translator

English ↔ Viracnon (Southern Catanduanes Bikol) ↔ Pandan Bikol (Northern Catanduanes Bikol).
NLLB-200-distilled-600M fine-tuned with LoRA on 3,000 native-speaker sentence pairs, merged and quantized to int8 (CTranslate2).

- Model (int8): https://huggingface.co/{model_repo}
- LoRA adapter: https://huggingface.co/{adapter_repo}
- Code: {github}

Team: Mark Angelo T. Perlas · Ernesto J. Araojo Jr. · Mario T. Icaranom · Franz Adriel T. Castilla
"""

SPACE_REQS = """transformers==4.57.6
sentencepiece>=0.2.0
protobuf>=4.25
ctranslate2==4.9.1
huggingface_hub>=0.34,<1.0
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True, help="Hugging Face username")
    ap.add_argument("--ct2_dir", default=os.path.join(ROOT, "outputs", "ct2-bikol-int8"))
    ap.add_argument("--space_name", default="bikol-nmt-demo")
    ap.add_argument("--model_name", default="bikol-nmt-ct2-int8")
    ap.add_argument("--adapter_name", default="bikol-nmt-lora")
    ap.add_argument("--github", default="https://github.com/DaVinci010011/bikol-nmt")
    ap.add_argument("--build_dir", default=os.path.join(ROOT, "space_build"))
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    model_repo, space_repo = f"{a.user}/{a.model_name}", f"{a.user}/{a.space_name}"

    if os.path.exists(a.build_dir):
        shutil.rmtree(a.build_dir)
    os.makedirs(a.build_dir)
    for f in ("bikol_config.py", "bikol_translator.py"):
        shutil.copy(os.path.join(ROOT, f), a.build_dir)
    shutil.copy(os.path.join(ROOT, "app", "gradio_ui.py"), a.build_dir)
    open(os.path.join(a.build_dir, "app.py"), "w").write(SPACE_APP.format(model_repo=model_repo))
    open(os.path.join(a.build_dir, "requirements.txt"), "w").write(SPACE_REQS)
    open(os.path.join(a.build_dir, "README.md"), "w", encoding="utf-8").write(
        SPACE_README.format(model_repo=model_repo, adapter_repo=f"{a.user}/{a.adapter_name}", github=a.github))
    print("Space files built in", a.build_dir)
    if a.dry_run:
        return

    from huggingface_hub import HfApi
    api = HfApi()
    if not os.path.isdir(a.ct2_dir):
        raise SystemExit(f"{a.ct2_dir} not found - run export_model.py first")
    api.create_repo(model_repo, repo_type="model", exist_ok=True)
    api.upload_folder(folder_path=a.ct2_dir, repo_id=model_repo, repo_type="model",
                      commit_message="int8 CTranslate2 model (NLLB-200 600M + Bikol LoRA, merged)")
    print("Model uploaded: https://huggingface.co/" + model_repo)
    api.create_repo(space_repo, repo_type="space", space_sdk="gradio", exist_ok=True)
    api.upload_folder(folder_path=a.build_dir, repo_id=space_repo, repo_type="space", commit_message="Gradio demo")
    print("Space uploaded: https://huggingface.co/spaces/" + space_repo + "  (first start takes 2-5 minutes)")


if __name__ == "__main__":
    main()
