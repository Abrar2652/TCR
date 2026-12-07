"""The witness (leak) gadget of the paper inside the pruned setting.

All TO estimands are computed on the grammar pruned to the target, so the witness must
survive pruning.  The earlier form Alt -> b G a does not (its direct actions b, a are not a
subsequence of a crit b); Alt -> a b G does.
"""
from tcr.cfg.membership import accepts
from tcr.core.types import Domain, Method
from tcr.repair.prune import prune_for_plan
from experiments.cegis_repair import ConsistentRepairSolver, enumerate_optimal
from experiments.to_exact import bounded_language

TARGET = ("a", "crit", "b")


def _gadget(alt_body):
    gold = Domain(frozenset({"a", "b", "crit"}), frozenset({"S", "Main", "Alt", "G"}), (
        Method("m0", "S", ("Main",)), Method("m1", "S", ("Alt",)),
        Method("m2", "Main", ("a", "G", "b")), Method("m3", "Alt", alt_body),
        Method("m4", "G", ("crit",))), "S")
    flawed = Domain(gold.primitives, gold.compounds, tuple(
        Method(m.mid, m.head, tuple(x for x in m.body if x != "crit")) for m in gold.methods), "S")
    return gold, flawed


def _lang(d, n=6):
    return set(bounded_language(d, n, cap=5000)[d.initial])


def test_old_gadget_alt_is_pruned():
    _, flawed = _gadget(("b", "G", "a"))
    assert "m3" not in {m.mid for m in prune_for_plan(flawed, TARGET).methods}


def test_new_gadget_survives_pruning_and_is_precision_blind():
    gold, flawed = _gadget(("a", "b", "G"))
    pf, pg = prune_for_plan(flawed, TARGET), prune_for_plan(gold, TARGET)
    assert {m.mid for m in pf.methods} == {m.mid for m in pg.methods} == {"m0", "m1", "m2", "m3", "m4"}
    gl = _lang(pg)
    assert gl == {("a", "crit", "b"), ("a", "b", "crit")}
    s = ConsistentRepairSolver(pf, set(TARGET))
    s.add_word(TARGET, True)
    r = s.solve(60)
    assert r["cost"] == 1 and r["optimal"]
    pool, complete = enumerate_optimal(s, 1, 50, 60)
    assert complete and len(pool) == 4            # Mid; Main (two slots); Alt between a and b
    langs = {frozenset(_lang(d)) for d, _, _, _ in pool}
    # the shared repair restores gold; the Main repair leaks "a b" (length L-1) and loses "a b crit"
    assert frozenset(gl) in langs
    assert frozenset({("a", "crit", "b"), ("a", "b")}) in langs
    # at length L = 3 every member is precise: a length-matched check is blind
    assert all(all(w in gl for w in L if len(w) == 3) for L in langs)


def test_new_gadget_second_plan_identifies_gold():
    gold, flawed = _gadget(("a", "b", "G"))
    pf = prune_for_plan(flawed, TARGET)
    s = ConsistentRepairSolver(pf, set(TARGET))
    s.add_word(TARGET, True)
    s.add_word(("a", "b", "crit"), True)              # in L(G^pi), so Prop. 4(i) applies
    r = s.solve(60)
    assert r["cost"] == 1 and r["optimal"]
    pool, complete = enumerate_optimal(s, 1, 50, 60)
    assert complete and len(pool) == 1
    d = pool[0][0]
    assert _lang(d) == _lang(prune_for_plan(gold, TARGET))
    assert accepts(d, TARGET)
