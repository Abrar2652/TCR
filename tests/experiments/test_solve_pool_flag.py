"""Solver and enumeration status must be reported, not reconstructed.

Regression: an earlier multiplan_repair._solve_pool dropped enumerate_optimal's flag and callers
rebuilt it as ``optimal and len(pool) < POOL_CAP``, so a time-cut enumeration looked complete,
and the one-model fallback looked like a fully enumerated pool.  The solver also stopped at the
K cap without separating a bounded result from a global one.
"""
from tcr.core.types import Domain, Method
from experiments import cegis_repair as cr
from experiments import multiplan_repair as mr
from experiments.agg_multiplan import complete_of
from experiments.cegis_repair import ConsistentRepairSolver


def _gadget():
    # crit removed from the shared compound Mid: two equal-cost repairs of the target
    prim = frozenset({"a", "b", "crit"})
    comp = frozenset({"S", "Main", "Alt", "Mid"})
    ms = (Method("s1", "S", ("Main",)), Method("s2", "S", ("Alt",)), Method("main", "Main", ("a", "Mid", "b")),
          Method("alt", "Alt", ("a", "b", "Mid")), Method("mid", "Mid", ()))
    return Domain(prim, comp, ms, "S")


def _solver(kmax=3):
    s = ConsistentRepairSolver(_gadget(), {"a", "b", "crit"}, kmax=kmax)
    s.add_word(("a", "crit", "b"), True)
    return s


def test_exhaustive_small_grammar_is_complete():
    pool, r = mr._solve_pool(_solver())
    assert r["global_certified"] and r["enum_exhausted"] and not r["fallback_used"]
    assert r["complete"] and r["n_distinct"] == len(pool) >= 2


def test_short_prefix_not_exhausted_stays_incomplete(monkeypatch):
    real = cr.enumerate_optimal

    def prefix(solver, cost, cap, time_limit, status=None):
        pool, _ = real(solver, cost, cap, time_limit)
        if status is not None:   # as if the time limit stopped it after one model
            status.update(enum_exhausted=False, enum_cap_reached=False, enum_interrupted=True, n_distinct=1)
        return pool[:1], False
    monkeypatch.setattr(mr, "enumerate_optimal", prefix)
    pool, r = mr._solve_pool(_solver())
    assert r["optimal"] and r["global_certified"]          # an earlier cost proof exists ...
    assert len(pool) == 1 < mr.POOL_CAP and not r["complete"]  # ... and the pool is still incomplete


def test_no_candidate_before_timeout_uses_fallback_and_stays_incomplete(monkeypatch):
    def nothing(solver, cost, cap, time_limit, status=None):
        if status is not None:
            status.update(enum_exhausted=False, enum_cap_reached=False, enum_interrupted=True, n_distinct=0)
        return [], False
    monkeypatch.setattr(mr, "enumerate_optimal", nothing)
    pool, r = mr._solve_pool(_solver())
    assert len(pool) == 1 and r["fallback_used"] and r["global_certified"] and not r["complete"]


def test_evaluation_subsample_cap_is_separate_from_enumeration(monkeypatch):
    monkeypatch.setattr(mr, "EVAL_CAP", 1)
    pool, r = mr._solve_pool(_solver())
    ev = mr.Evaluator(lambda w: 1, 3, [])
    row = dict(ev.pool(pool, r["complete"]), seconds=1.0)
    assert complete_of(row) and row["evaluated"] < row["pool_size"]   # complete, but not all evaluated


def test_cost_above_k_raises_k_to_a_certificate():
    # the global optimum puts crit crit into Mid (cost 2); at K=1 only a cost-3 repair spread over
    # Main, Alt and Mid fits, and with cost > K and K < safe_k nothing is certified
    s = ConsistentRepairSolver(_gadget(), {"a", "b", "crit"}, kmax=1)
    s.add_word(("a", "crit", "crit", "b"), True)
    s.add_word(("a", "b", "crit", "crit"), True)
    r = s.solve(60, k_cap=1)
    assert r["optimal"] and r["cost"] == 3 and not r["global_certified"] and r["stop_reason"] == "k_cap"
    s2 = ConsistentRepairSolver(_gadget(), {"a", "b", "crit"}, kmax=1)
    s2.add_word(("a", "crit", "crit", "b"), True)
    s2.add_word(("a", "b", "crit", "crit"), True)
    r2 = s2.solve(60, k_cap=None)
    assert r2["global_certified"] and r2["cost"] == 2 and r2["stop_reason"] == "certified"


def test_global_infeasibility_is_certified_at_safe_k():
    s = ConsistentRepairSolver(_gadget(), {"a", "b", "crit"}, kmax=1)
    s.add_word(("a", "crit", "b"), True)
    s.add_word(("a", "crit", "b"), False)   # contradictory labels: no consistent repair exists
    r = s.solve(60, k_cap=None)
    assert r["infeasible_certified"] and r["kmax"] >= s.safe_k() == 3 and r["stop_reason"] == "infeasible_certified"


def test_old_records_trusted_only_below_enum_limit():
    assert complete_of(dict(complete=True, seconds=12.0))
    assert not complete_of(dict(complete=True, seconds=1099.3))          # may have been time-cut
    assert complete_of(dict(complete=True, seconds=1099.3, enum_flag=True))  # written by the fixed code
    assert not complete_of(dict(complete=False, enum_flag=True))
