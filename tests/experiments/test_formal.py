"""Regression fixtures for the PO restoration statement (fast)."""
import random
from itertools import product

import pytest
from tcr.cfg.membership import accepts
from tcr.core.types import Domain, Method

from experiments import posets as P
from experiments.formal import prop2_counterexample, verify_theorem
from experiments.to_exact import (bounded_language, escaping_edges_precision,
                             exact_distinct_precision, exact_generator_validity,
                             language_upto)


def fig2():
    prim = frozenset({"a", "b", "crit"})
    comp = frozenset({"S", "Main", "Alt", "G"})
    base = [Method("s1", "S", ("Main",)), Method("s2", "S", ("Alt",))]
    gold = Domain(prim, comp, tuple(base + [Method("main", "Main", ("a", "G", "b")),
                  Method("alt", "Alt", ("b", "G", "a")), Method("g", "G", ("crit",))]), "S")
    shared = gold
    bad = Domain(prim, comp, tuple(base + [Method("main", "Main", ("a", "crit", "G", "b")),
                 Method("alt", "Alt", ("b", "G", "a")), Method("g", "G", ())]), "S")
    return gold, shared, bad


def _pr(rep, gold, N=6):
    lr, lg = language_upto(rep, N), language_upto(gold, N)
    return len(lr & lg), len(lr), len(lg), sorted(lg - lr), sorted(lr - lg)


def test_fig2_fixture():
    gold, shared, bad = fig2()
    target = ("a", "crit", "b")
    assert language_upto(gold, 6) == {("a", "crit", "b"), ("b", "crit", "a")}
    both, nr, ng, lost, added = _pr(bad, gold)
    assert (both, nr, ng) == (1, 2, 2)                 # full precision 1/2, recall 1/2
    assert lost == [("b", "crit", "a")] and added == [("b", "a")]   # witnesses
    d3 = exact_distinct_precision(bad, gold, 3)
    assert (d3["valid"], d3["n"]) == (1, 1)            # length-three precision 1/1
    assert accepts(bad, target)                        # target success 1
    both, nr, ng, lost, added = _pr(shared, gold)
    assert (both, nr, ng, lost, added) == (2, 2, 2, [], [])
    d3 = exact_distinct_precision(shared, gold, 3)
    assert (d3["valid"], d3["n"]) == (2, 2) and accepts(shared, target)
    # generator-weighted validity at L=3 is also 1 for the bad repair: the
    # length-matched statistic is blind to the leak in this witness
    assert exact_generator_validity(bad, gold, 3) == 1.0


def test_fig2_escaping_edges_hand_calculation():
    gold, shared, bad = fig2()
    e = escaping_edges_precision(language_upto(bad, 6), sorted(language_upto(gold, 6)))
    # hand calculation: enabled 2+1+1+1 (trace a crit b) + 2+1 (trace b crit a,
    # leaves the model after 'b'); one escaping edge (b -> a).  1 - 1/8.
    assert (e["escaping"], e["enabled"], e["nonfitting_traces"]) == (1, 8, 1)
    assert e["precision"] == pytest.approx(0.875)
    e2 = escaping_edges_precision(language_upto(shared, 6), sorted(language_upto(gold, 6)))
    assert e2["precision"] == 1.0


def test_prop2_counterexample():
    r = prop2_counterexample()
    assert r["implies_a_p"] and r["implies_b_p"] and r["target_preserved"]
    assert r["metrics"]["precision"] == 1.0            # occurrence-order precision 1
    assert r["metrics"]["recall"] == 0.5               # ... but gold extensions lost
    assert all(e.index(3) < e.index(2) for e in r["lost_gold_extensions"])  # p before u
    assert len(r["lost_gold_extensions"]) == 2
    assert r["n_added_nongold"] == 1 < len(r["gold_incident_covers"]) == 2
    assert sorted(r["algorithm1_added"]) == [(0, 3), (1, 3)]


@pytest.mark.parametrize("n,universe,retained", [
    (2, "all", "induced"), (3, "all", "induced"), (3, "all", "explicit"),
    (4, "incident", "induced"), (4, "incident", "explicit")])
def test_theorem_A_bruteforce(n, universe, retained):
    st = verify_theorem(n, universe, retained)
    assert st["n_failures"] == 0, st["failures"]
    assert st["both_hold"] >= st["cases"]


def test_algorithm1_equals_direct_restore_tiny():
    for n in (2, 3, 4):
        for rows in P.all_posets(n):
            O = P.pairs_from_rows(rows)
            for p in range(n):
                C, trace = P.algorithm1(n, O, p)
                assert P.closure(n, C) == P.closure(n, P.direct_restore(n, O, p)) == O
                assert len(trace) == len(P.incident_covers(n, O, p))
                for w, e in trace:   # the added pair is violated by THAT witness
                    assert w.index(e[0]) > w.index(e[1])
                # explicit-edge deletion gives the same additions
                cov = P.covers(n, O)
                C2, tr2 = P.algorithm1(n, O, p, retained=P.retained_explicit(n, cov, p))
                assert P.closure(n, C2) == O and len(tr2) == len(trace)


def test_redundant_edge_encodings_are_one_order():
    # retained a<b; adding b<p implies a<p: with/without explicit a<p is ONE order
    a, b, p = 0, 1, 2
    assert P.closure(3, {(a, b), (b, p)}) == P.closure(3, {(a, b), (b, p), (a, p)})


def test_recurring_labels_extension_vs_string_units():
    labels = ("a", "b", "a")
    O = {(0, 1), (1, 2)}
    C = {(0, 1)}
    assert P.ext_metrics(3, C, O)["precision"] == pytest.approx(1 / 3)
    assert P.str_metrics(labels, C, O)["precision"] == pytest.approx(1 / 2)
    assert len(P.linexts(3, C)) == 3 and len(P.action_strings(labels, P.linexts(3, C))) == 2


def test_cyclic_intersection_has_zero_shared_extensions():
    m = P.ext_metrics(2, {(0, 1)}, {(1, 0)})
    assert m["nBoth"] == 0 and m["precision"] == 0.0 and m["recall"] == 0.0
    assert P.count_linext(2, {(0, 1), (1, 0)}) == 0


def test_count_linext_matches_enumeration():
    rng = random.Random(0)
    for _ in range(200):
        n = rng.randint(1, 6)
        pairs = {(x, y) for x in range(n) for y in range(x + 1, n) if rng.random() < 0.3}
        assert P.count_linext(n, pairs) == len(P.linexts(n, pairs))


def _rand_grammar(rng):
    nts = ["S", "A", "B"][: rng.randint(1, 3)]
    ts = ["x", "y"]
    ms = []
    for i, h in enumerate(nts):
        for j in range(rng.randint(1, 3)):
            body = tuple(rng.choice(nts + ts + ts) for _ in range(rng.randint(0, 3)))
            ms.append(Method(f"m{i}_{j}", h, body))
    return Domain(frozenset(ts), frozenset(nts), tuple(ms), "S")


def test_earley_vs_independent_bounded_enumeration():
    """Earley recognizer vs set-fixed-point enumeration on random tiny grammars
    (epsilon productions, unit cycles, left/right recursion, ambiguity)."""
    rng = random.Random(1)
    n_cases = n_strings = n_eps = 0
    for _ in range(150):
        d = _rand_grammar(rng)
        n_eps += any(len(m.body) == 0 for m in d.methods)
        lang = bounded_language(d, 4)["S"]
        for L in range(0, 5):
            for w in product("xy", repeat=L):
                n_strings += 1
                assert accepts(d, w) == (w in lang), (d, w)
        n_cases += 1
    assert n_cases == 150 and n_strings == 150 * 31 and n_eps > 20
