"""Upload the sample documents to a running backend: python scripts/seed_data.py"""
import os
from pathlib import Path

import requests

API = os.getenv("KNOWFLOW_API", "http://localhost:8000")
folder = Path(__file__).resolve().parent.parent / "data" / "sample_documents"
files = [("files", (p.name, p.read_bytes())) for p in sorted(folder.glob("*")) if p.is_file()]
for result in requests.post(f"{API}/documents/upload", files=files, timeout=1800).json():
    print(result["filename"], "->", result["status"], result.get("chunks", result.get("error", "")))
