import pytest

from specdec import best_gamma, expected_tokens, simulate, speedup


def test_no_drafts_is_plain_decoding():
    assert expected_tokens(0.7, 0) == pytest.approx(1)
    assert speedup(0.7, 0, 0.1) == pytest.approx(1)


def test_perfect_draft_gives_gamma_plus_one():
    assert expected_tokens(1, 4) == 5


def test_monte_carlo_matches_closed_form():
    for alpha, gamma in [(0.6, 3), (0.8, 5), (0.9, 8)]:
        assert simulate(alpha, gamma, steps=100_000) == pytest.approx(expected_tokens(alpha, gamma), rel=0.01)


def test_expensive_draft_can_lose():
    assert speedup(0.5, 4, 0.5) < 1


def test_cheaper_draft_wants_longer_gamma():
    assert best_gamma(0.8, 0.05) > best_gamma(0.8, 0.5)
