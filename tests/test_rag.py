from rag import split

def test_split_returns_multiple_chunks():
    text = " ".join(["software"] * 300)
    assert len(split(text)) > 1

def test_split_preserves_short_text():
    text = "software maintenance testing"
    assert split(text)[0] == text

def test_split_empty_text():
    assert split("") == []

def test_split_uses_overlap():
    text = " ".join([f"word{i}" for i in range(200)])
    chunks = split(text)
    assert chunks[0].split()[-30:] == chunks[1].split()[:30]
