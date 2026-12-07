"""Proposition 4(ii): the vertex-cover reduction for single-plan insertion repair.

Graph (V, E) with edges e_1..e_m.  Flawed domain: S -> E_1 ... E_m; E_i -> # V_u | # V_v for
e_i = {u, v}; V_v -> (empty) (gold: V_v -> c).  Target (# c)^m.  The minimum repair cost equals
the vertex-cover number; checked against brute force on random small graphs.
"""
import itertools
import random

from tcr.core.types import Domain, Method
from tcr.repair.prune import prune_for_plan
from experiments.cegis_repair import ConsistentRepairSolver


def _instance(n, edges):
    ms = [Method("s", "S", tuple(f"E{i}" for i in range(len(edges))))]
    for i, (u, v) in enumerate(edges):
        ms += [Method(f"e{i}u", f"E{i}", ("#", f"V{u}")), Method(f"e{i}v", f"E{i}", ("#", f"V{v}"))]
    ms += [Method(f"v{x}", f"V{x}", ()) for x in range(n)]
    comps = frozenset({"S"} | {f"E{i}" for i in range(len(edges))} | {f"V{x}" for x in range(n)})
    return Domain(frozenset({"#", "c"}), comps, tuple(ms), "S"), ("#", "c") * len(edges)


def _vc(n, edges):
    for k in range(n + 1):
        for C in itertools.combinations(range(n), k):
            if all(u in C or v in C for u, v in edges):
                return k


def test_min_repair_cost_equals_vertex_cover():
    rng = random.Random(0)
    for _ in range(25):
        n = rng.randint(2, 5)
        pairs = [(u, v) for u in range(n) for v in range(u + 1, n)]
        edges = rng.sample(pairs, rng.randint(1, min(5, len(pairs))))
        d, target = _instance(n, edges)
        pf = prune_for_plan(d, target)
        used = {x for e in edges for x in e}          # isolated vertices are unreachable
        assert len(pf.methods) == 1 + 2 * len(edges) + len(used)   # survives pruning
        s = ConsistentRepairSolver(pf, set(target))
        s.add_word(target, True)
        r = s.solve(120)
        assert r["optimal"] and r["cost"] == _vc(n, edges), (n, edges, r["cost"])
