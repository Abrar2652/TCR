"""Non-chain benchmark and noisy learner: structural invariants."""
import random

from experiments import posets as P
from experiments.po_noisy import run_noisy_unit
from experiments.po_nonchain import _layered, _series_parallel, parse_tasknet, synthetic_posets


def test_synthetic_posets_are_nonchain_acyclic_and_distinct():
    recs = synthetic_posets(per_cell=5, seed=1)
    assert len({(m["domain"], m["order"]) for m in recs}) == len(recs)
    for m in recs:
        n = len(m["names"])
        assert P.is_acyclic(n, m["order"]) and P.count_linext(n, m["order"]) > 1
        assert m["order"] == P.covers(n, m["order"])


def test_series_parallel_and_layered_generators_are_acyclic():
    rng = random.Random(0)
    for _ in range(50):
        for g in (_series_parallel, _layered):
            assert P.is_acyclic(8, g(8, rng))


def test_tasknet_parser(tmp_path):
    f = tmp_path / "p.hddl"
    f.write_text("(define (problem p) (:domain d) (:htn :tasks (and (t1 (a x)) (t2 (b y)) (t3 (c z)))"
                 " :ordering (and (< t1 t2)) :constraints ()) (:init))")
    subs, order, kw = parse_tasknet(str(f))
    assert [t for _, t in subs] == ["a", "b", "c"] and order == {(0, 1)} and not kw


def test_noiseless_bayes_identifies_gold_and_noise_is_survivable():
    # diamond: 0 < 1, 0 < 2, 1 < 3, 2 < 3
    m = dict(domain="t", name="diamond", file="-", names=("a", "b", "c", "d"), isprim=(True,) * 4,
             order=frozenset({(0, 1), (0, 2), (1, 3), (2, 3)}))
    for p in range(4):
        rs = [r for r in run_noisy_unit(m, p, 0) if r["stage"] == "ok"]
        assert all(r["truth_in_space"] for r in rs)
        for r in rs:
            if r["eta"] == 0.0:
                assert r["by_budget"]["32"]["exact"]
        bayes = [r for r in rs if r["learner"] == "bayes" and r["eta"] == 0.1]
        assert sum(r["by_budget"]["32"]["exact"] for r in bayes) == len(bayes)
