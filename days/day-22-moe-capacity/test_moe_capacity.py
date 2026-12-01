import random

import pytest

from moe_capacity import route, router_probs


def test_uniform_router_aux_loss_is_one():
    probs = [[0.7 if i == t % 4 else 0.1 for i in range(4)] for t in range(8)]
    assert route(probs, 1, 1.0)["aux_loss"] == pytest.approx(4 * sum(0.25 * 0.25 for _ in range(4)))


def test_overflow_is_dropped():
    probs = [[0.9, 0.1]] * 4  # every token wants expert 0
    r = route(probs, 1, 1.0)  # capacity 2 per expert
    assert r["capacity"] == 2 and r["drop_rate"] == 0.5


def test_more_capacity_never_drops_more():
    probs = router_probs(512, 8, 1.0, random.Random(1))
    rates = [route(probs, 2, cf)["drop_rate"] for cf in (1.0, 1.5, 2.0)]
    assert rates == sorted(rates, reverse=True)


def test_skew_raises_aux_loss():
    flat = route(router_probs(512, 8, 0.0, random.Random(2)), 2, 1.25)["aux_loss"]
    skewed = route(router_probs(512, 8, 1.0, random.Random(2)), 2, 1.25)["aux_loss"]
    assert skewed > flat
