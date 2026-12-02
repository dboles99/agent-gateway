from settings import mode


def test_default_mode_is_safe():
    assert mode({}) == "safe"
