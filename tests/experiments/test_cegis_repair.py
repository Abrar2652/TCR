"""Consistent-repair solver vs. an independent brute force.

Brute force: every multiset of single insertions (target alphabet + OFF) up to
cost 2, applied sequentially with deduplication on the repaired bodies; a
repair is consistent iff it accepts every valid plan and rejects every invalid
plan (Earley membership on the alphabet-restricted grammar).
"""
import random

from tcr.cfg.membership import accepts
from tcr.core.types import Domain, Method
from experiments.cegis_repair import OFF, ConsistentRepairSolver
from experiments.to_audit import restrict_alphabet
from experiments.to_exact import bounded_language
from test_asp_repair import _rand_case
from test_formal import fig2


def _restricted(d, alpha):
    full = Domain(d.primitives | {OFF}, d.compounds, d.methods, d.initial)
    return restrict_alphabet(full, set(alpha))


def _ok(d, alpha, pos, neg):
    r = _restricted(d, alpha)
    if not r.methods:
        return False
    return all(accepts(r, w) for w in pos) and not any(accepts(r, w) for w in neg)


def brute_min_consistent(flawed, alpha, pos, neg, max_cost=2):
    syms = sorted(alpha) + [OFF]
    if _ok(flawed, alpha, pos, neg):
        return 0
    frontier = {(): flawed}
    for c in range(1, max_cost + 1):
        nxt = {}
        for _, d in frontier.items():
            for mi, m in enumerate(d.methods):
                for p in range(len(m.body) + 1):
                    for a in syms:
                        ms = list(d.methods)
                        ms[mi] = Method(m.mid, m.head, m.body[:p] + (a,) + m.body[p:])
                        d2 = Domain(d.primitives, d.compounds, tuple(ms), d.initial)
                        k = tuple(sorted((x.mid, x.body) for x in d2.methods))
                        nxt.setdefault(k, d2)
        frontier = nxt
        if any(_ok(d, alpha, pos, neg) for d in frontier.values()):
            return c
    return None


def test_fig2_negative_forces_shared_repair():
    gold, _, _ = fig2()
    flawed = Domain(gold.primitives, gold.compounds, tuple(
        Method(m.mid, m.head, tuple(x for x in m.body if x != "crit")) for m in gold.methods), "S")
    target = ("a", "crit", "b")
    alpha = set(target) | {x for m in gold.methods for x in m.body if x in gold.primitives}
    s = ConsistentRepairSolver(flawed, alpha)
    s.add_word(target, True)
    r = s.solve(60)
    assert r["cost"] == 1 and r["optimal"]
    # counterexample loop with the gold language as validator
    gl = set(bounded_language(gold, 6, cap=5000)["S"])
    negs = []
    rr = r
    for _ in range(6):
        d, key, _, _ = s.apply(rr["atoms"])
        bad = [w for w in sorted(bounded_language(d, 6, cap=5000)[d.initial]) if w not in gl]
        if not bad:
            break
        negs.append(bad[0])
        s.add_word(bad[0], False)
        rr = s.solve(60)
    d, key, _, _ = s.apply(rr["atoms"])
    assert all(w in gl for w in bounded_language(d, 6, cap=5000)[d.initial])
    assert accepts(d, target)


def test_solver_matches_bruteforce_with_labels():
    rng = random.Random(11)
    n = 0
    tried = 0
    while n < 30 and tried < 3000:
        tried += 1
        case = _rand_case(rng)
        if case is None:
            continue
        flawed, target = case
        alpha = set(target)
        try:
            lang = sorted(bounded_language(restrict_alphabet(flawed, alpha), 5, cap=2000)
                          .get(flawed.initial, {}))
        except Exception:
            continue
        lang = [w for w in lang if w and w != target]
        if not lang:
            continue
        neg = rng.sample(lang, min(len(lang), rng.randint(1, 2)))
        pos = [target]
        bf = brute_min_consistent(flawed, alpha, pos, neg, max_cost=2)
        s = ConsistentRepairSolver(flawed, alpha, kmax=2)
        for w in pos:
            s.add_word(w, True)
        for w in neg:
            s.add_word(w, False)
        r = s.solve(60, k_cap=4)
        if bf is None:
            assert r["unsat"] or r["cost"] > 2
        else:
            assert r["cost"] == bf, (flawed, target, neg, r["cost"], bf)
            d, _, _, _ = s.apply(r["atoms"])
            assert all(accepts(d, w) for w in pos)
            assert not any(accepts(d, w) for w in neg)
        n += 1
    assert n >= 20


def test_gadget_second_plan_identifies_gold():
    """Proposition (iii): one valid plan through the other branch makes every
    minimum-cost consistent repair equal to the gold restriction."""
    from experiments.cegis_repair import enumerate_optimal
    gold, _, _ = fig2()
    flawed = Domain(gold.primitives, gold.compounds, tuple(
        Method(m.mid, m.head, tuple(x for x in m.body if x != "crit")) for m in gold.methods), "S")
    alpha = {"a", "b", "crit"}
    s = ConsistentRepairSolver(flawed, alpha)
    s.add_word(("a", "crit", "b"), True)
    r = s.solve(60)
    pool, complete = enumerate_optimal(s, r["cost"], 100, 60)
    assert r["cost"] == 1 and complete and len(pool) == 3          # M*: G, or Main (two slots)
    s.add_word(("b", "crit", "a"), True)
    r = s.solve(60)
    pool, complete = enumerate_optimal(s, r["cost"], 100, 60)
    assert r["cost"] == 1 and complete and len(pool) == 1
    d = pool[0][0]
    gl = set(bounded_language(gold, 6, cap=5000)["S"])
    assert set(bounded_language(d, 6, cap=5000)[d.initial]) == gl


def test_optimal_pool_matches_bruteforce():
    from experiments.cegis_repair import enumerate_optimal
    rng = random.Random(23)
    n = tried = 0
    while n < 15 and tried < 3000:
        tried += 1
        case = _rand_case(rng)
        if case is None:
            continue
        flawed, target = case
        alpha = set(target)
        try:
            lang = sorted(bounded_language(restrict_alphabet(flawed, alpha), 5, cap=2000).get(flawed.initial, {}))
        except Exception:
            continue
        lang = [w for w in lang if w and w != target]
        neg = rng.sample(lang, min(len(lang), 1)) if lang else []
        s = ConsistentRepairSolver(flawed, alpha, kmax=2)
        s.add_word(target, True)
        for w in neg:
            s.add_word(w, False)
        r = s.solve(60, k_cap=4)
        if r["atoms"] is None or r["cost"] > 2:
            continue
        pool, complete = enumerate_optimal(s, r["cost"], 5000, 60)
        assert complete
        # brute force: all consistent repairs of exactly that cost (sequential insertions, dedup by bodies)
        syms = sorted(alpha) + [OFF]
        frontier = {(): flawed}
        for _ in range(r["cost"]):
            nxt = {}
            for d in frontier.values():
                for mi, m in enumerate(d.methods):
                    for p in range(len(m.body) + 1):
                        for a in syms:
                            ms = list(d.methods)
                            ms[mi] = Method(m.mid, m.head, m.body[:p] + (a,) + m.body[p:])
                            d2 = Domain(d.primitives, d.compounds, tuple(ms), d.initial)
                            nxt.setdefault(tuple(sorted((x.mid, x.body) for x in d2.methods)), d2)
            frontier = nxt
        bf = {tuple(sorted((x.mid, x.body) for x, y in zip(d.methods, flawed.methods) if x.body != y.body))
              for d in frontier.values() if _ok(d, alpha, [target], neg)}
        assert {k for _, k, _, _ in pool} == bf, (flawed, target, neg)
        n += 1
    assert n >= 10


def test_safe_k_certificate_matches_brute_force():
    """Starting at K=1 with no cap, the solver stops only at a certified global result
    (cost <= K, or K >= safe_k = longest valid plan); that result equals brute force, and a
    certified infeasibility means brute force finds nothing either."""
    rng = random.Random(77)
    n = tried = 0
    while n < 25 and tried < 4000:
        tried += 1
        case = _rand_case(rng)
        if case is None:
            continue
        flawed, target = case
        alpha = set(target)
        try:
            lang = sorted(bounded_language(restrict_alphabet(flawed, alpha), 5, cap=2000)
                          .get(flawed.initial, {}))
        except Exception:
            continue
        lang = [w for w in lang if w and w != target]
        if not lang:
            continue
        neg = rng.sample(lang, min(len(lang), rng.randint(1, 2)))
        if rng.random() < 0.3:
            neg = neg + [target]          # contradictory: infeasible
        pos = [target]
        bf = brute_min_consistent(flawed, alpha, pos, neg, max_cost=3)
        s = ConsistentRepairSolver(flawed, alpha, kmax=1)
        for w in pos:
            s.add_word(w, True)
        for w in neg:
            s.add_word(w, False)
        r = s.solve(120, k_cap=None)
        assert r["stop_reason"] in ("certified", "infeasible_certified"), r["stop_reason"]
        if r["infeasible_certified"]:
            assert bf is None
        elif bf is not None:
            assert r["cost"] == bf
        else:
            assert r["cost"] > 3
        n += 1
    assert n >= 20
