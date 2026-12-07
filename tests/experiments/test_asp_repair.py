import random
from tcr.cfg.membership import accepts
from tcr.core.types import Domain, Method
from experiments.asp_repair import exhaustive_min_cost, min_cost_repairs
from experiments.to_exact import bounded_language
from test_formal import fig2


def test_fig2_pool_is_exact():
    gold, shared, bad = fig2()
    flawed = Domain(gold.primitives, gold.compounds, tuple(
        Method(m.mid, m.head, tuple(x for x in m.body if x != "crit")) for m in gold.methods), "S")
    r = min_cost_repairs(flawed, ("a", "crit", "b"))
    assert r["cost"] == 1 and r["exact_cost"] and r["complete_pool"]
    keys = {k for _, k in r["repairs"]}
    assert keys == {(("g", ("crit",)),), (("main", ("a", "crit", "G", "b")),),
                    (("main", ("a", "G", "crit", "b")),)}
    c, bf = exhaustive_min_cost(flawed, ("a", "crit", "b"))
    assert c == 1 and bf == keys


def _rand_case(rng):
    nts = ["S", "A", "B"][: rng.randint(2, 3)]
    ts = ["x", "y", "z"]
    ms = []
    for i, h in enumerate(nts):
        for j in range(rng.randint(1, 2)):
            later = nts[i + 1:] if rng.random() < 0.8 else nts
            body = tuple(rng.choice(later + ts + ts) if later else rng.choice(ts) for _ in range(rng.randint(1, 3)))
            ms.append(Method(f"m{i}_{j}", h, body))
    gold = Domain(frozenset(ts), frozenset(nts), tuple(ms), "S")
    try:
        lang = sorted(w for w in bounded_language(gold, 6, cap=3000)["S"] if 2 <= len(w))
    except Exception:
        return None
    if not lang:
        return None
    target = rng.choice(lang)
    # delete up to 2 random terminal occurrences
    occ = [(mi, k) for mi, m in enumerate(ms) for k, s in enumerate(m.body) if s in ts]
    rng.shuffle(occ)
    drop = set(occ[: rng.randint(1, 2)])
    fm = tuple(Method(m.mid, m.head, tuple(s for k, s in enumerate(m.body) if (mi, k) not in drop))
               for mi, m in enumerate(ms))
    flawed = Domain(gold.primitives, gold.compounds, fm, "S")
    if accepts(flawed, target):
        return None
    return flawed, target


def test_asp_matches_exhaustive_bruteforce():
    rng = random.Random(3)
    n = 0
    while n < 40:
        case = _rand_case(rng)
        if case is None:
            continue
        flawed, target = case
        c, bf = exhaustive_min_cost(flawed, target, max_cost=2)
        r = min_cost_repairs(flawed, target, time_limit=60)
        assert r["exact_cost"] and r["complete_pool"]
        if c is None:
            assert r["cost"] > 2
        else:
            assert r["cost"] == c, (flawed, target)
            assert {k for _, k in r["repairs"]} == bf, (flawed, target)
        for d, _ in r["repairs"]:
            assert accepts(d, target)
        n += 1
