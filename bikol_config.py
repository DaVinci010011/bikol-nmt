"""
bikol_config.py - settings shared by train.py, evaluate.py, export_model.py and the API.

Language codes
--------------
NLLB-200 has no code for Catanduanes Bikol (no "bcl_Latn"), so each dialect is
mapped to an existing NLLB language token that the model already knows and that
is close to it. The LoRA adapter then teaches the model what that token means for
our dialect. The public API uses the dialect names from the project instructions.

  API code    Dialect                                   NLLB token used inside the model
  bcl_South   Viracnon (Southern Catanduanes Bikol)     tgl_Latn  (Tagalog - closest Central Philippine
                                                                   language in NLLB; ~46% shared words)
  bcl_North   Pandan Bikol (Northern Catanduanes Bikol) war_Latn  (Waray - Pandan shares forms such as
                                                                   baray/balay "house", ardaw/adlaw "day")
  eng_Latn    English                                   eng_Latn
"""

BASE_MODEL = "facebook/nllb-200-distilled-600M"

# API code -> (display name, NLLB token, column name in data/trilingual.csv)
LANGUAGES = {
    "eng_Latn":  ("English", "eng_Latn", "english"),
    "bcl_South": ("Viracnon (Southern Catanduanes Bikol)", "tgl_Latn", "Viracnon"),
    "bcl_North": ("Pandan Bikol (Northern Catanduanes Bikol)", "war_Latn", "Pandan"),
}

# Translation directions the adapter is trained and evaluated on (source, target).
DIRECTIONS = [
    ("eng_Latn", "bcl_South"), ("bcl_South", "eng_Latn"),
    ("eng_Latn", "bcl_North"), ("bcl_North", "eng_Latn"),
    ("bcl_South", "bcl_North"), ("bcl_North", "bcl_South"),
]

# LoRA and training defaults - all inside the ranges required by the project instructions
# (rank 8-16, alpha 16-32, dropout 0.05, lr 3e-4, 15-30 epochs, AdamW, linear decay + warmup, q_proj/v_proj).
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "v_proj"]
LEARNING_RATE = 3e-4
EPOCHS = 20
WARMUP_RATIO = 0.06
BATCH_SIZE = 16
MAX_LENGTH = 128
SEED = 42

# Decoding
NUM_BEAMS = 4
MAX_NEW_TOKENS = 96


def nllb_code(api_code: str) -> str:
    return LANGUAGES[api_code][1]


def direction_name(src: str, tgt: str) -> str:
    short = {"eng_Latn": "en", "bcl_South": "vir", "bcl_North": "pan"}
    return f"{short[src]}-{short[tgt]}"
