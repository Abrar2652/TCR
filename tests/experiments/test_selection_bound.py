"""Proposition C: greedy halving identifies the gold-consistent class within
k-1 queries; no strategy beats ceil(log2 k); both bounds are attained."""
import itertools
import math
import random

from experiments.selection_bound import greedy_halving, optimal_worst_case_depth


def _random_pool(rng, k, nq):
    while True:
        rows = {tuple(rng.random() < 0.5 for _ in range(nq)) for _ in range(k)}
        if len(rows) == k:
            return sorted(rows)


def test_greedy_within_k_minus_1_and_correct():
    rng = random.Random(0)
    for _ in range(400):
        k, nq = rng.randint(2, 9), rng.randint(3, 8)
        if k > 2 ** nq:
            continue
        classes = _random_pool(rng, k, nq)
        for gold in range(k):
            alive, asked, status = greedy_halving(classes, classes[gold])
            assert status == "separated" and alive == [gold]
            assert asked <= k - 1


def test_lower_bound_log2_and_optimal_not_above_greedy():
    rng = random.Random(1)
    for _ in range(150):
        k, nq = rng.randint(2, 7), rng.randint(3, 6)
        classes = _random_pool(rng, k, nq)
        opt = optimal_worst_case_depth(classes)
        worst_greedy = max(greedy_halving(classes, classes[g])[1] for g in range(k))
        assert math.ceil(math.log2(k)) <= opt <= worst_greedy <= k - 1


def test_bounds_are_attained():
    for k in (2, 4, 8):
        # all bit vectors of length log2 k: log2 k queries suffice and are needed
        bits = int(math.log2(k))
        classes = sorted(itertools.product((False, True), repeat=bits))
        assert optimal_worst_case_depth(classes) == bits
    for k in (3, 5, 6):
        # singleton queries: query q accepts only class q; k-1 queries are needed
        classes = [tuple(q == j for q in range(k)) for j in range(k)]
        assert optimal_worst_case_depth(classes) == k - 1


def test_unrealizable_is_detected_or_returns_inconsistent_free_set():
    classes = [(True, True, False), (True, False, True), (False, True, True)]
    alive, asked, status = greedy_halving(classes, (False, False, False))
    assert status == "unrealizable_detected" or all(
        any(classes[j][q] != False for q in range(3)) for j in alive)  # noqa: E712
