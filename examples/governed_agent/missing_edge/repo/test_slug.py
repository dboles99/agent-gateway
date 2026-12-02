from slug import slugify


def test_slug_collapses_and_trims_whitespace():
    assert slugify("  Hello   Dubai  ") == "hello-dubai"
