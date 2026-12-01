"""
scripts/download_model.py - download the trained models from the Hugging Face Hub, so the
web app runs on any laptop without re-training.

  python scripts/download_model.py
    -> outputs/ct2-bikol-int8   (int8 model used by the web app, ~660 MB)
    -> outputs/lora-bikol       (LoRA adapter, ~9.5 MB; for evaluate.py / the PyTorch backend)
"""
import argparse
import os

from huggingface_hub import snapshot_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="GeekJabberwocky")
    ap.add_argument("--skip_adapter", action="store_true")
    a = ap.parse_args()
    jobs = [(f"{a.user}/bikol-nmt-ct2-int8", "ct2-bikol-int8")]
    if not a.skip_adapter:
        jobs.append((f"{a.user}/bikol-nmt-lora", "lora-bikol"))
    for repo, folder in jobs:
        dest = os.path.join(ROOT, "outputs", folder)
        print(f"Downloading {repo} -> {dest}")
        snapshot_download(repo, local_dir=dest)
    print("Done. Start the app with:  uvicorn app.main:app --port 8000")
