"""
bikol_translator.py - one Translator class used by evaluate.py and the web API.

Backends
  "hf"   PyTorch + Hugging Face: base NLLB model, with or without the LoRA adapter
         (adapter=None gives the zero-shot baseline). Works on GPU or CPU.
  "ct2"  CTranslate2 int8 model made by export_model.py (merged + quantized).
         Fast on CPU - used for the live demo to meet the < 300 ms latency target.

translate() returns, for every input sentence:
  text        the translation
  confidence  0-1: geometric mean of the probabilities of the generated tokens
              (exp of the average token log-probability of the chosen beam)
  latency_ms  wall-clock time of the call divided by the number of sentences
"""
import math
import os
import time

import bikol_config as C


def physical_cores():
    """CPU cores without hyper-threading (usually faster for CTranslate2); override with BIKOL_THREADS."""
    if os.environ.get("BIKOL_THREADS"):
        return int(os.environ["BIKOL_THREADS"])
    try:
        import psutil
        n = psutil.cpu_count(logical=False)
        if n:
            return n
    except Exception:
        pass
    return max(1, (os.cpu_count() or 2) // 2)


class Translator:
    def __init__(self, backend="hf", base_model=C.BASE_MODEL, adapter=None, ct2_dir=None,
                 device=None, num_beams=C.NUM_BEAMS, max_new_tokens=C.MAX_NEW_TOKENS, use_vmap=False, threads=None):
        self.backend, self.num_beams, self.max_new_tokens = backend, num_beams, max_new_tokens
        self.use_vmap = bool(use_vmap and ct2_dir and os.path.exists(os.path.join(ct2_dir, "vmap.txt")))
        from transformers import AutoTokenizer
        if backend == "hf":
            import torch
            from transformers import AutoModelForSeq2SeqLM
            self.torch = torch
            self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            tok_src = adapter if adapter and os.path.exists(os.path.join(adapter, "tokenizer_config.json")) else base_model
            self.tokenizer = AutoTokenizer.from_pretrained(tok_src)
            model = AutoModelForSeq2SeqLM.from_pretrained(base_model)
            if adapter:
                from peft import PeftModel
                model = PeftModel.from_pretrained(model, adapter)
                model = model.merge_and_unload()          # same outputs, faster inference
            if self.device == "cuda":
                model = model.half()
            self.model = model.to(self.device).eval()
        elif backend == "ct2":
            import ctranslate2
            # fix_mistral_regex=False only silences a false "Mistral tokenizer" warning that transformers 4.57
            # shows because the CTranslate2 folder has its own config.json; NLLB tokenization is unchanged.
            self.tokenizer = AutoTokenizer.from_pretrained(ct2_dir, fix_mistral_regex=False)
            self.model = ctranslate2.Translator(ct2_dir, device=device or "cpu", compute_type="int8",
                                                inter_threads=1, intra_threads=threads or physical_cores())
        else:
            raise ValueError("backend must be 'hf' or 'ct2'")

    # ------------------------------------------------------------------ public
    def translate(self, texts, src, tgt, batch_size=16):
        """texts: list of str; src/tgt: API codes (eng_Latn, bcl_South, bcl_North)."""
        out = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i:i + batch_size]
            t0 = time.perf_counter()
            res = self._hf(chunk, src, tgt) if self.backend == "hf" else self._ct2(chunk, src, tgt)
            ms = (time.perf_counter() - t0) * 1000 / max(1, len(chunk))
            for text, conf in res:
                out.append({"text": text, "confidence": round(conf, 4), "latency_ms": round(ms, 1)})
        return out

    def count_tokens(self, text, src):
        self.tokenizer.src_lang = C.nllb_code(src)
        return len(self.tokenizer(text).input_ids)

    # ------------------------------------------------------------------ backends
    def _hf(self, texts, src, tgt):
        torch = self.torch
        self.tokenizer.src_lang = C.nllb_code(src)
        enc = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=C.MAX_LENGTH).to(self.device)
        with torch.no_grad():
            gen = self.model.generate(**enc, forced_bos_token_id=self.tokenizer.convert_tokens_to_ids(C.nllb_code(tgt)),
                                      num_beams=self.num_beams, max_new_tokens=self.max_new_tokens,
                                      return_dict_in_generate=True, output_scores=True)
            trans = self.model.compute_transition_scores(gen.sequences, gen.scores, gen.beam_indices
                                                         if self.num_beams > 1 else None, normalize_logits=self.num_beams == 1)
        texts_out = self.tokenizer.batch_decode(gen.sequences, skip_special_tokens=True)
        res = []
        for j, t in enumerate(texts_out):
            s = trans[j]
            s = s[torch.isfinite(s) & (s != 0)] if s.numel() else s
            conf = math.exp(float(s.mean())) if s.numel() else 0.0
            res.append((t.strip(), min(1.0, max(0.0, conf))))
        return res

    def _ct2(self, texts, src, tgt):
        self.tokenizer.src_lang = C.nllb_code(src)
        src_tokens = [self.tokenizer.convert_ids_to_tokens(self.tokenizer.encode(t, truncation=True, max_length=C.MAX_LENGTH))
                      for t in texts]
        tgt_code = C.nllb_code(tgt)
        results = self.model.translate_batch(src_tokens, target_prefix=[[tgt_code]] * len(texts), beam_size=self.num_beams,
                                             max_decoding_length=self.max_new_tokens, return_scores=True,
                                             use_vmap=self.use_vmap)
        res = []
        for r in results:
            toks = [t for t in r.hypotheses[0] if t != tgt_code]
            text = self.tokenizer.decode(self.tokenizer.convert_tokens_to_ids(toks), skip_special_tokens=True)
            conf = math.exp(r.scores[0]) if r.scores else 0.0      # score = length-normalized log-probability
            res.append((text.strip(), min(1.0, max(0.0, conf))))
        return res
