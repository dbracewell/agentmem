from agentmem.names import normalize_name


def test_normalize_name_folds_case_width_and_whitespace():
    assert normalize_name("  Ada   LOVELACE ") == "ada lovelace"
    assert normalize_name("ＡＢＣ") == "abc"


def test_normalize_name_is_idempotent():
    for name in ["Straße", "İstanbul", "école", "A\tB\nC"]:
        once = normalize_name(name)
        assert normalize_name(once) == once
