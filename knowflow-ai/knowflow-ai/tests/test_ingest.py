import pytest

from backend import ingest


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"word{i}" for i in range(500))
    chunks = ingest.chunk_text(text, size=200, overlap=50)
    assert len(chunks) > 5
    assert all(len(c) <= 200 for c in chunks)
    assert chunks[0].split()[-1] in chunks[1].split()  # overlap keeps context


def test_empty_text_gives_no_chunks():
    assert ingest.chunk_text("   ") == []


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        ingest.chunk_text("hello world", size=10, overlap=10)


def test_clean_text_collapses_whitespace():
    assert ingest.clean_text("a   b \n\n\n\n c") == "a b\n\nc"


@pytest.mark.parametrize("name,data", [
    ("virus.exe", b"MZ"), ("empty.txt", b""), ("fake.pdf", b"not a pdf"), ("fake.docx", b"hello"),
])
def test_validate_rejects_bad_files(name, data):
    with pytest.raises(ingest.IngestError):
        ingest.validate(name, data)


def test_validate_accepts_text():
    assert ingest.validate("notes.TXT", b"hello") == ".txt"


def test_build_chunks_keeps_page_zero_for_text(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("Hello world. " * 100)
    chunks = ingest.build_chunks(f)
    assert chunks and all(c["page"] == 0 for c in chunks)


def test_blank_file_is_rejected(tmp_path):
    f = tmp_path / "blank.txt"
    f.write_text("   \n  ")
    with pytest.raises(ingest.IngestError):
        ingest.build_chunks(f)
