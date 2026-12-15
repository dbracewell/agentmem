from agentmem.ingest.hashing import normalize_text, text_hash


def test_normalize_text_unifies_line_endings_and_trims():
    assert normalize_text("\n\na  \r\nb\t\rc\n\n") == "a\nb\nc"


def test_text_hash_ignores_editor_differences_but_not_content():
    assert text_hash("a \r\nb\n") == text_hash("a\nb")
    assert text_hash("a\nb") != text_hash("a\nc")
    assert len(text_hash("x")) == 64


def test_text_hash_accepts_lone_surrogates():
    assert len(text_hash("bad \ud800 text")) == 64
