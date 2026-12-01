"""
app/gradio_ui.py - Gradio version of the translator (extra live demo).

The graded web interface is the Bootstrap page (app/static/index.html). This Gradio page
uses the SAME model and the SAME feedback database, and is available
  * locally at  http://127.0.0.1:8000/gradio   (mounted inside the FastAPI app, app/main.py)
  * publicly through a temporary share link   (scripts/gradio_share.py)
"""
import gradio as gr

import bikol_config as C

CHOICES = [(v[0], k) for k, v in C.LANGUAGES.items()]      # (label shown, API code)
EXAMPLES = [["Where are you going?", "eng_Latn", "bcl_South"],
            ["Good morning, Lola.", "eng_Latn", "bcl_North"],
            ["Mapa sain ka?", "bcl_South", "eng_Latn"],
            ["Siin ka mapunta?", "bcl_North", "eng_Latn"]]


def build_demo(translate_fn, feedback_fn):
    """
    translate_fn(text, src, tgt) -> dict(translated_text, confidence_score, inference_latency_ms) or raises ValueError
    feedback_fn(dict) -> feedback id
    """
    def do_translate(text, src, tgt):
        try:
            r = translate_fn(text, src, tgt)
        except ValueError as e:
            raise gr.Error(str(e))
        if r.get("source") == "translation_memory":
            info = f"✅ **Verified translation** (validated sentence from our corpus) &nbsp;·&nbsp; {r['inference_latency_ms']} ms"
        else:
            label = f" ({r['confidence_label']})" if r.get("confidence_label") else ""
            info = (f"**Confidence:** {round(r['confidence_score'] * 100)}%{label} &nbsp;·&nbsp; "
                    f"**Latency:** {r['inference_latency_ms']} ms")
        if r.get("warning"):
            info += f"\n\n⚠️ {r['warning']}"
        last = {"source_text": text.strip(), "source_lang": src, "target_lang": tgt,
                "translated_text": r["translated_text"], "confidence_score": r["confidence_score"]}
        return r["translated_text"], info, last

    def swap(src, tgt, out):
        return tgt, src, out or "", "", "", None

    def report(last, suggestion, comment):
        if not last:
            raise gr.Error("Translate a sentence first.")
        fid = feedback_fn({**last, "suggested_translation": suggestion, "comment": comment})
        gr.Info(f"Report #{fid} saved. Thank you!")
        return "", ""

    with gr.Blocks(title="Catanduanes Bikol Translator", theme=gr.themes.Soft()) as demo:
        gr.Markdown("## Catanduanes Bikol Translator\nEnglish · Viracnon (Southern) · Pandan Bikol (Northern) — NLLB-200 + LoRA")
        last = gr.State(None)
        with gr.Row():
            src = gr.Dropdown(CHOICES, value="eng_Latn", label="From")
            swap_btn = gr.Button("⇆ Swap", scale=0, min_width=90)
            tgt = gr.Dropdown(CHOICES, value="bcl_South", label="To")
        with gr.Row():
            inp = gr.Textbox(label="Source text", lines=5, max_length=500, show_copy_button=True,
                             placeholder="Type a sentence to translate...")
            out = gr.Textbox(label="Translation", lines=5, interactive=False, show_copy_button=True)
        info = gr.Markdown()
        btn = gr.Button("Translate", variant="primary")
        gr.Examples(EXAMPLES, inputs=[inp, src, tgt])
        with gr.Accordion("Report Inaccurate Translation", open=False):
            sug = gr.Textbox(label="Correct translation (optional)", max_length=500)
            com = gr.Textbox(label="What is wrong? (optional)", max_length=300)
            rep = gr.Button("Submit report", variant="stop")
        btn.click(do_translate, [inp, src, tgt], [out, info, last])
        inp.submit(do_translate, [inp, src, tgt], [out, info, last])
        swap_btn.click(swap, [src, tgt, out], [src, tgt, inp, out, info, last])
        rep.click(report, [last, sug, com], [sug, com])
    return demo
