from rag import split, load_chunks, calculate_maintenance_cost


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


def test_load_chunks_from_txt(tmp_path):
    file = tmp_path / "notes.txt"
    file.write_text("Software maintenance is important.", encoding="utf-8")

    chunks = load_chunks(tmp_path)

    assert len(chunks) == 1
    assert chunks[0]["file"] == "notes.txt"
    assert chunks[0]["page"] == 1


def test_maintenance_cost_calculation():
    result = calculate_maintenance_cost(
        "What is the maintenance cost for Rs 4000000 at 10 percent?"
    )
    assert "₹400,000" in result


def test_maintenance_cost_without_numbers():
    assert calculate_maintenance_cost("What is maintenance cost?") is None
