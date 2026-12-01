"""
export_model.py - Task 2.4: model export and quantization for fast inference.

Steps
  1. load NLLB-200 600M + the LoRA adapter and MERGE them into one model (no extra cost at inference)
  2. save the merged model (outputs/merged-bikol)
  3. convert it to CTranslate2 with INT8 quantization (outputs/ct2-bikol-int8, ~600 MB instead of ~2.4 GB)
     -> used by the web API on a normal laptop CPU to reach the < 300 ms latency target

Run (after train.py):
  python export_model.py
  python export_model.py --adapter USER/bikol-nmt-lora      # adapter from the Hub
"""
import argparse
import os
import shutil

import bikol_config as C


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", default=C.BASE_MODEL)
    p.add_argument("--adapter", default="outputs/lora-bikol")
    p.add_argument("--merged_dir", default="outputs/merged-bikol")
    p.add_argument("--ct2_dir", default="outputs/ct2-bikol-int8")
    p.add_argument("--quantization", default="int8", choices=["int8", "int8_float16", "float16", "float32"])
    p.add_argument("--keep_merged", action="store_true", help="keep the merged PyTorch copy (~2.4 GB)")
    a = p.parse_args()

    from peft import PeftModel
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    print("Loading base model and adapter ...")
    tokenizer = AutoTokenizer.from_pretrained(a.adapter if os.path.exists(os.path.join(a.adapter, "tokenizer_config.json"))
                                              else a.base_model)
    model = AutoModelForSeq2SeqLM.from_pretrained(a.base_model)
    model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
    model.save_pretrained(a.merged_dir)
    tokenizer.save_pretrained(a.merged_dir)
    print("Merged model saved:", a.merged_dir)

    import ctranslate2
    if os.path.exists(a.ct2_dir):
        shutil.rmtree(a.ct2_dir)
    ctranslate2.converters.TransformersConverter(a.merged_dir).convert(a.ct2_dir, quantization=a.quantization)
    tokenizer.save_pretrained(a.ct2_dir)          # the API reads the tokenizer from the same folder
    size = sum(os.path.getsize(os.path.join(a.ct2_dir, f)) for f in os.listdir(a.ct2_dir)) / 1e6
    print(f"CTranslate2 {a.quantization} model saved: {a.ct2_dir} ({size:.0f} MB)")
    if not a.keep_merged:
        shutil.rmtree(a.merged_dir)


if __name__ == "__main__":
    main()
