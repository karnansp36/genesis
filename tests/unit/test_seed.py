"""Tests for seeded random utility ensuring reproducibility."""

from genesis.core.seed import set_seed, temporary_seed


def test_set_seed_reproducibility() -> None:
    set_seed(12345)
    import random

    seq1 = [random.random() for _ in range(5)]

    set_seed(12345)
    seq2 = [random.random() for _ in range(5)]

    assert seq1 == seq2


def test_temporary_seed_isolation() -> None:
    import random

    random.seed(999)
    baseline_val = random.random()

    # Reset baseline
    random.seed(999)

    with temporary_seed(42) as rng1:
        vals1 = [rng1.randint(0, 1000) for _ in range(5)]

    with temporary_seed(42) as rng2:
        vals2 = [rng2.randint(0, 1000) for _ in range(5)]

    assert vals1 == vals2

    # Global generator was unaffected
    post_val = random.random()
    assert baseline_val == post_val
