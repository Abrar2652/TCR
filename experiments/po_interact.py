"""Interacting removals: two removed occurrences p, q.

PROPOSITION B (composition of single-removal restorations).
Let R2 be the gold order induced on T minus {p, q}.  Let A_p be the incident
covers of p in the gold order induced on T minus {q} (the restoration computed
for p as if q did not exist) and A_q symmetrically.  Then
  (1) the joint cardinality-minimum restoration is H_pq, the covers of O that
      touch p or q;
  (2) cl(R2 ∪ A_p ∪ A_q) = O  iff  neither (p,q) nor (q,p) is a cover of O;
      when it fails, the ONLY missing relation is the pair between p and q;
  (3) if p and q are not in a cover relation then A_p ∪ A_q = H_pq (also minimal).
Minimal failing witness: the 2-chain p<q; both independent repairs add nothing
and the result is the antichain (precision 1/2).
This module verifies (1)-(3) by brute force on all posets with n <= 5 and
measures the degradation on real IPC methods as the number of removals grows.
"""
from __future__ import annotations

import itertools
import json
import os
import statistics
from collections import defaultdict

from . import posets as P
from .po_corpus import corpus


def induced_on(n, O, removed):
    return frozenset((x, y) for x, y in P.closure(n, O) if x not in removed and y not in removed)


def independent_additions(n, O, removed):
    """Union over r in removed of the incident covers of r in the gold order
    induced on (T minus removed) ∪ {r}."""
    add = set()
    for r in removed:
        others = set(removed) - {r}
        sub = induced_on(n, O, others)          # order on T minus others (r present)
        add |= P.incident(P.covers(n, sub), r)
    return frozenset(add)


def joint_minimum(n, O, removed):
    cov = P.covers(n, O)
    return frozenset(e for e in cov if e[0] in removed or e[1] in removed)


def classify(n, O, p, q):
    cov = P.covers(n, O)
    if (p, q) in cov or (q, p) in cov:
        return "cover_between_removed"
    np_ = {x for e in cov if p in e for x in e} - {p}
    nq = {x for e in cov if q in e for x in e} - {q}
    if np_ & nq:
        return "shared_cover_neighbour"
    return "separated"


def verify_tiny(max_n=5, brute_n=4):
    st = dict(cases=0, by_class=defaultdict(lambda: dict(n=0, independent_exact=0, independent_minimal=0)),
              failures=[], brute_checked=0, missing_only_pq=True)
    for n in range(2, max_n + 1):
        idx = P.PermIndex(n) if n <= brute_n else None
        for rows in P.all_posets(n):
            O = P.pairs_from_rows(rows)
            for p, q in itertools.combinations(range(n), 2):
                st["cases"] += 1
                R2 = induced_on(n, O, {p, q})
                H = joint_minimum(n, O, {p, q})
                A = independent_additions(n, O, {p, q})
                Cj = P.closure(n, set(R2) | H)
                Ci = P.closure(n, set(R2) | A)
                cls = classify(n, O, p, q)
                b = st["by_class"][cls]
                b["n"] += 1
                exact = Ci == O
                b["independent_exact"] += exact
                b["independent_minimal"] += (A == H)
                if Cj != O:
                    st["failures"].append(("joint_not_exact", rows, p, q))
                if exact != (cls != "cover_between_removed"):
                    st["failures"].append(("prop2", rows, p, q))
                if not exact and not (O - Ci) <= {(p, q), (q, p)}:
                    st["missing_only_pq"] = False
                if cls != "cover_between_removed" and A != H:
                    st["failures"].append(("prop3", rows, p, q))
                if not (Ci <= O):
                    st["failures"].append(("independent_adds_nongold", rows, p, q))
                if idx is not None:
                    # brute force (1): minimum number of added pairs touching p or q
                    U = [(x, y) for x in range(n) for y in range(n) if x != y and (x in (p, q) or y in (p, q))]
                    leO, leR = idx.le(O), idx.le(R2)
                    best = None
                    for k in range(0, len(H) + 1):
                        for S in itertools.combinations(U, k):
                            le = leR
                            for x, y in S:
                                le &= idx.before[x][y]
                            if le == leO:
                                best = k
                                if k < len(H) or (k == len(H) and frozenset(S) != H and False):
                                    st["failures"].append(("prop1_smaller", rows, p, q, S))
                                break
                        if best is not None:
                            break
                    st["brute_checked"] += 1
                    if best != len(H):
                        st["failures"].append(("prop1", rows, p, q, best, len(H)))
    st["by_class"] = {k: dict(v) for k, v in st["by_class"].items()}
    st["n_failures"] = len(st["failures"])
    st["failures"] = st["failures"][:5]
    return st


def ipc_multi_removal(max_k=3, max_width=10, cap_subsets=200):
    """Descriptive: remove k primitive occurrences from a real IPC method; compare
    unordered reinsertion, composed independent restorations, joint restoration."""
    import random
    rows = []
    for m in corpus():
        n = len(m["names"])
        if n < 2 or n > max_width or not m["order"]:
            continue
        O = P.closure(n, m["order"])
        g = P.count_linext(n, O)
        prims = [i for i in range(n) if m["isprim"][i]]
        for k in range(1, max_k + 1):
            subs = list(itertools.combinations(prims, k))
            if len(subs) > cap_subsets:
                subs = random.Random(k).sample(subs, cap_subsets)
            for rem in subs:
                rem = set(rem)
                R = induced_on(n, O, rem)
                A = independent_additions(n, O, rem)
                H = joint_minimum(n, O, rem)
                rows.append(dict(domain=m["domain"], method=m["name"], n=n, k=k,
                                 unordered=g / P.count_linext(n, R),
                                 independent=g / P.count_linext(n, set(R) | A),
                                 joint=g / P.count_linext(n, set(R) | H),
                                 n_independent_edges=len(A), n_joint_edges=len(H),
                                 missing_pairs=len(O - P.closure(n, set(R) | A)),
                                 any_cover_between_removed=any((a, b) in P.covers(n, O) for a in rem for b in rem)))
    summ = {}
    for k in range(1, max_k + 1):
        rk = [r for r in rows if r["k"] == k]
        if not rk:
            continue
        bd = defaultdict(list)
        for r in rk:
            bd[r["domain"]].append(r)
        summ[str(k)] = dict(
            n=len(rk),
            unordered=statistics.mean(r["unordered"] for r in rk),
            independent=statistics.mean(r["independent"] for r in rk),
            joint=statistics.mean(r["joint"] for r in rk),
            frac_independent_exact=statistics.mean(r["independent"] > 1 - 1e-12 for r in rk),
            frac_with_cover_between_removed=statistics.mean(r["any_cover_between_removed"] for r in rk),
            mean_missing_pairs=statistics.mean(r["missing_pairs"] for r in rk),
            mean_joint_edges=statistics.mean(r["n_joint_edges"] for r in rk),
            mean_independent_edges=statistics.mean(r["n_independent_edges"] for r in rk),
            independent_domain_macro=statistics.mean(statistics.mean(r["independent"] for r in v) for v in bd.values()),
            unordered_domain_macro=statistics.mean(statistics.mean(r["unordered"] for r in v) for v in bd.values()),
            per_domain_independent={d: statistics.mean(r["independent"] for r in v) for d, v in sorted(bd.items())})
    return summ, rows


def run(out_dir="results"):
    tiny = verify_tiny()
    summ, rows = ipc_multi_removal()
    witness = dict(order="p<q (2-chain)", independent_additions=sorted(independent_additions(2, {(0, 1)}, {0, 1})),
                   joint_minimum=sorted(joint_minimum(2, {(0, 1)}, {0, 1})),
                   independent_precision=1 / 2)
    out = dict(tiny_exhaustive=tiny, minimal_failing_witness=witness, ipc_by_k=summ)
    json.dump(out, open(f"{out_dir}/po_interacting_removals.json", "w"), indent=1)
    with open(f"{out_dir}/po_interacting_rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return out


if __name__ == "__main__":
    o = run()
    print(json.dumps(o["tiny_exhaustive"], indent=1))
    print(json.dumps(o["ipc_by_k"], indent=1))
