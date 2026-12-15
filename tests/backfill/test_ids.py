import pytest

from agentmem.ids import new_id


def test_new_id_has_prefix_and_26_crockford_characters():
    value = new_id("doc")
    prefix, _, body = value.partition("_")
    assert prefix == "doc"
    assert len(body) == 26
    assert set(body) <= set("0123456789ABCDEFGHJKMNPQRSTVWXYZ")


def test_new_ids_are_unique():
    assert len({new_id("x") for _ in range(200)}) == 200


@pytest.mark.parametrize("prefix", ["", "Doc", "1a", "a_b", "a-b"])
def test_invalid_prefix_is_rejected(prefix):
    with pytest.raises(ValueError, match="invalid id prefix"):
        new_id(prefix)
