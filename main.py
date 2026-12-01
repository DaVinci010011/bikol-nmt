"""
main.py - API entry point (Project Instructions: "API logic (main.py)").

The FastAPI application lives in app/main.py; this file only re-exports it so both commands work:
  uvicorn main:app --port 8000
  uvicorn app.main:app --port 8000
"""
from app.main import app  # noqa: F401
