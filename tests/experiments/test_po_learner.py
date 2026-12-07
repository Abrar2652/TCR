import random
from experiments import posets as P
from experiments.po_learner import HiddenGold, hypotheses, run_binary, run_edge_teacher, safe_order, to_order


def test_learners_identify_gold_on_all_tiny_posets():
    rng = random.Random(0)
    n_cases = 0
    for n in (2, 3, 4):
        for rows in P.all_posets(n):
            O = P.pairs_from_rows(rows)
            for p in range(n):
                R = P.retained_induced(n, O, p)
                for target in P.linexts(n, O)[:2]:
                    hyps, _ = hypotheses(n, R, p, target)
                    orders = {P.closure(n, to_order(n, R, p, h)) for h in hyps}
                    assert len(orders) == len(hyps)          # distinct closures
                    assert O in orders                       # truth is in the prior
                    for pol in ("disagreement", "random_dist"):
                        g = HiddenGold(n, O, p)
                        r = run_binary(n, R, p, target, g, pol, 64, rng)
                        assert r["stop"] == "identified" and len(r["survivors"]) == 1
                        assert P.closure(n, to_order(n, R, p, r["survivors"][0])) == O
                        assert g.n_queries("edge") == 0      # no privileged access
                        for snap in r["history"]:            # safe output never loses recall
                            assert g.evaluate(safe_order(n, R, p, snap))["recall"] == 1.0
                    g = HiddenGold(n, O, p)
                    C, calls = run_edge_teacher(n, R, p, g)
                    assert P.closure(n, C) == O and calls == len(P.incident_covers(n, O, p)) + 2
                    n_cases += 1
    assert n_cases > 1000


def test_one_rejected_trace_is_compatible_with_several_missing_relations():
    # chain a<b<p (covers), target a b p; rejecting 'p a b' cannot tell a<p from b<p
    n, p = 3, 2
    O = {(0, 1), (1, 2)}
    R = P.retained_induced(n, O, p)
    hyps, _ = hypotheses(n, R, p, (0, 1, 2))
    g = HiddenGold(n, O, p)
    assert g.label((2, 0, 1)) is False
    surv = [h for h in hyps if not ((h[0] & ~0) == 0 and (h[1] & 0) == 0)]  # reject B = {}
    assert len(surv) == 2      # {a<p} and {a<p, b<p} both explain the rejection
