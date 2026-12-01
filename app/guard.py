"""
app/guard.py - safeguards around the model (used by the API and the Gradio page).

1. Translation memory: if the input is (apart from case, spaces and punctuation) one of the 1,500
   validated corpus sentences, the validated human translation is returned and labelled
   "translation_memory". Everything else is translated by the model ("model").
   evaluate.py never uses this - all reported BLEU/chrF++/TER scores are from the model alone.
2. Unknown-word check: source words never seen in the training data are listed; if most words are
   unknown the user is warned that the translation is unreliable.
3. Wrong-language check: warns when the text looks like another language than the one selected
   (e.g. English typed while "Pandan" is chosen as the source).
4. Confidence bands (calibrated on the 1,320 test translations, see results/confidence_calibration.md):
     >= 0.70 high (14% of these were poor), 0.50-0.70 medium, < 0.50 low (about half were poor).
The model is never blocked from translating new sentences - generalising to them is its purpose;
the user is told how much to trust the result.
"""
import os
import re

import pandas as pd

import bikol_config as C

WORD = re.compile(r"[a-zñ]+(?:['-][a-zñ]+)*")
HIGH, LOW = 0.70, 0.50


def words(t):
    return WORD.findall(str(t).lower())


def norm(t):
    return " ".join(words(t))


class Guard:
    def __init__(self, data_dir):
        df = pd.read_csv(os.path.join(data_dir, "trilingual.csv"), dtype=str).fillna("")
        cols = {k: v[2] for k, v in C.LANGUAGES.items()}
        # translation memory: (src, tgt, normalized source) -> validated target
        self.memory = {}
        for s, scol in cols.items():
            for t, tcol in cols.items():
                if s != t:
                    for a, b in zip(df[scol], df[tcol]):
                        if a and b:
                            self.memory.setdefault((s, t, norm(a)), b)
        train = df[df.split == "train"]
        self.vocab = {k: set(w for x in train[c] for w in words(x)) for k, c in cols.items()}
        self.all_vocab = {k: set(w for x in df[c] for w in words(x)) for k, c in cols.items()}

    def lookup(self, text, src, tgt):
        return self.memory.get((src, tgt, norm(text)))

    def check(self, text, src, confidence):
        """Return (warning or None, list of unknown words)."""
        ws = words(text)
        if not ws:
            return None, []
        unknown = sorted(set(w for w in ws if w not in self.vocab[src] and not w[0].isdigit()))
        share = sum(w in unknown for w in ws) / len(ws)
        # does the text fit another language clearly better than the selected one?
        fit = {k: sum(w in v for w in ws) / len(ws) for k, v in self.all_vocab.items()}
        best = max(fit, key=fit.get)
        if best != src and fit[best] >= 0.6 and fit[best] - fit[src] >= 0.3:
            return (f"This text looks like {C.LANGUAGES[best][0]}, not {C.LANGUAGES[src][0]}. "
                    "Please check the 'From' language."), unknown
        if len(ws) >= 2 and share >= 0.5:
            return (f"{round(share * 100)}% of the words were never seen in our training data "
                    f"({', '.join(unknown[:5])}{'...' if len(unknown) > 5 else ''}). "
                    "The translation is likely unreliable."), unknown
        if confidence < LOW:
            return "Low confidence: this translation is likely to contain errors. Please verify it.", unknown
        return None, unknown


def confidence_label(c):
    return "high" if c >= HIGH else "medium" if c >= LOW else "low"
