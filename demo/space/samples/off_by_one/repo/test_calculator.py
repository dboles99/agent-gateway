from calculator import sum_to


def test_sum_to_includes_the_endpoint():
    assert sum_to(3) == 6
