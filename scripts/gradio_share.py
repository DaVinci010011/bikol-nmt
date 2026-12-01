"""
scripts/gradio_share.py - temporary PUBLIC link to the Gradio demo (free alternative to a
Hugging Face Space, which now needs a paid plan for Gradio apps).

Runs the same model and the same feedback database as the web app, and prints a public URL
like https://xxxx.gradio.live that works for up to one week while this program keeps running.

  python scripts/gradio_share.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

from app import main as web  # noqa: E402  (same translator, validation and SQLite feedback as the API)
from app.gradio_ui import build_demo  # noqa: E402

if __name__ == "__main__":
    web.init_db()
    web.load_model()
    if web.state["translator"] is None:
        sys.exit("Model not loaded: " + str(web.state["error"]) + "\nRun: python scripts/download_model.py")

    def translate(text, src, tgt):
        try:
            return web.run_translation(text, src, tgt)
        except web.NotReady as e:
            raise ValueError(str(e))

    build_demo(translate, web.save_feedback).launch(share=True)
