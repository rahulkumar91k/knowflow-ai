"""Document ingestion: validate -> extract text (keeping page numbers) -> clean -> chunk."""
import re
from pathlib import Path

from . import config


class IngestError(Exception):
    """A user-facing problem with an uploaded file."""


def validate(filename: str, data: bytes) -> str:
    """Check extension, size and file signature. Returns the lower-case extension."""
    ext = Path(filename).suffix.lower()
    if ext not in config.ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(config.ALLOWED_EXTENSIONS))
        raise IngestError(f"Unsupported file type '{ext or 'none'}'. Allowed: {allowed}.")
    if not data:
        raise IngestError("The file is empty.")
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise IngestError(f"File is larger than {config.MAX_UPLOAD_MB} MB.")
    if ext == ".pdf" and not data.startswith(b"%PDF"):
        raise IngestError("This file is not a valid PDF.")
    if ext == ".docx" and not data.startswith(b"PK"):
        raise IngestError("This file is not a valid DOCX.")
    return ext


def _read_pdf(path: Path):
    import fitz  # PyMuPDF

    try:
        with fitz.open(path) as doc:
            return [(i + 1, page.get_text()) for i, page in enumerate(doc)]
    except Exception as exc:
        raise IngestError(f"Could not read the PDF: {exc}") from exc


def _read_docx(path: Path):
    import docx  # python-docx

    try:
        document = docx.Document(str(path))
    except Exception as exc:
        raise IngestError(f"Could not read the DOCX: {exc}") from exc
    paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
    return [(0, "\n\n".join(paragraphs))]  # page 0 = no page numbers available


def _read_text(path: Path):
    try:
        return [(0, path.read_text(encoding="utf-8"))]
    except UnicodeDecodeError as exc:
        raise IngestError("Text files must be UTF-8 encoded.") from exc


def extract_pages(path: Path):
    readers = {".pdf": _read_pdf, ".docx": _read_docx, ".txt": _read_text, ".md": _read_text}
    return readers[path.suffix.lower()](path)


def clean_text(text: str) -> str:
    text = text.replace("\r", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, size: int = None, overlap: int = None):
    """Split text into overlapping chunks, preferring paragraph/sentence/word boundaries."""
    size = size or config.CHUNK_SIZE
    overlap = config.CHUNK_OVERLAP if overlap is None else overlap
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    text = text.strip()
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            for sep in ("\n\n", ". ", "\n", " "):
                idx = text.rfind(sep, start + size // 2, end)
                if idx != -1:
                    end = idx + len(sep)
                    break
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
        nxt = text.find(" ", start, end)  # begin the next chunk on a word boundary
        if nxt != -1:
            start = nxt + 1
    return chunks


def build_chunks(path: Path):
    """Return [{'text': ..., 'page': ...}] for a stored file. Page 0 means 'not applicable'."""
    chunks = []
    for page, text in extract_pages(path):
        for piece in chunk_text(clean_text(text)):
            chunks.append({"text": piece, "page": page})
    if not chunks:
        raise IngestError("No readable text found (scanned PDFs need OCR, which is not supported).")
    return chunks
