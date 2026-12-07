"""Brute-force verification of the finite-poset restoration statement (appendix,
Proposition A1) and its regression fixtures.

THEOREM A (single known removal, induced retained order).
Let (T, O) be a finite strict partial order (O transitively closed), p in T,
R = O restricted to T minus {p} (so relations that held only through p are
retained), and H_p the cover relations of O incident to p.  For a set A of added
precedence pairs with R ∪ A acyclic, let C = cl(R ∪ A).  Then
  (a) every gold extension is preserved  (LE(O) ⊆ LE(C))   iff  C ⊆ O;
  (b) extension precision is 1           (LE(C) ⊆ LE(O))   iff  O ⊆ C;
  (c) hence both hold iff C = O;
  (d) C = O implies H_p ⊆ A, and A = H_p gives C = O; so H_p is the unique
      cardinality-minimum set of added pairs, |A|min = |H_p| (0 for isolated p).
  (e) within the gold-edge-only family (A ⊆ O) recall is automatic and
      precision 1 iff H_p ⊆ A  (the original Proposition 2, correctly scoped).
  (f) WITHOUT the recall obligation the minimum for precision 1 can be strictly
      smaller than |H_p| (non-gold edge counterexample).
The same minimum holds when the retained order is the closure of the explicit
cover edges not touching p (the "explicit-edge" deletion variant),
because every non-incident cover of O survives that deletion.
"""
from __future__ import annotations

from itertools import combinations

from .posets import (PermIndex, all_posets, closure_rows, covers, incident,
                     is_acyclic_rows, pairs_from_rows, rows_from_pairs)


def verify_theorem(n: int, universe: str = "all", retained: str = "induced", p_values=None):
    """Exhaustively check Theorem A over all labeled posets on n elements.

    universe: 'all' (any ordered pair may be added) or 'incident' (pairs touching p).
    retained: 'induced' or 'explicit' (closure of non-incident cover edges).
    Returns a dict of counts; 'failures' must be empty.
    """
    idx = PermIndex(n)
    posets = all_posets(n)
    st = dict(n=n, universe=universe, retained=retained, posets=len(posets), cases=0,
              addition_sets=0, acyclic_sets=0, both_hold=0, precision_only_cheaper=0,
              isolated_p=0, failures=[])
    for Orows in posets:
        O = pairs_from_rows(Orows)
        leO = idx.le(O)
        cov = covers(n, O)
        for p in (range(n) if p_values is None else p_values):
            st["cases"] += 1
            Hp = incident(cov, p)
            if not incident(O, p):
                st["isolated_p"] += 1
            if retained == "induced":
                R = frozenset((x, y) for x, y in O if x != p and y != p)
            else:
                R = pairs_from_rows(closure_rows(rows_from_pairs(
                    n, [(x, y) for x, y in cov if x != p and y != p])))
            leR = idx.le(R)
            U = [(x, y) for x in range(n) for y in range(n) if x != y and (x, y) not in R
                 and (universe == "all" or x == p or y == p)]
            target_bit = leO & -leO  # a fixed gold extension (the target)
            min_both = None
            min_prec_target = None
            argmin_both = []
            for mask in range(1 << len(U)):
                st["addition_sets"] += 1
                A = [U[i] for i in range(len(U)) if mask >> i & 1]
                leC = leR
                for x, y in A:
                    leC &= idx.before[x][y]
                if leC == 0:
                    continue  # cyclic
                st["acyclic_sets"] += 1
                Crows = closure_rows(rows_from_pairs(n, list(R) + A))
                assert is_acyclic_rows(Crows)
                C = pairs_from_rows(Crows)
                recall1 = (leO & ~leC) == 0
                prec1 = (leC & ~leO) == 0
                if recall1 != (C <= O):
                    st["failures"].append(("a", Orows, p, A))
                if prec1 != (O <= C):
                    st["failures"].append(("b", Orows, p, A))
                if (recall1 and prec1) != (C == O):
                    st["failures"].append(("c", Orows, p, A))
                if recall1 and prec1:
                    st["both_hold"] += 1
                    if not Hp <= set(A):
                        st["failures"].append(("d-necessity", Orows, p, A))
                    if min_both is None or len(A) < min_both:
                        min_both, argmin_both = len(A), [frozenset(A)]
                    elif len(A) == min_both:
                        argmin_both.append(frozenset(A))
                if set(A) <= O and prec1 != (Hp <= set(A)):
                    st["failures"].append(("e", Orows, p, A))
                if prec1 and (leC & target_bit):
                    if min_prec_target is None or len(A) < min_prec_target:
                        min_prec_target = len(A)
            if min_both != len(Hp) or argmin_both != [frozenset(Hp)]:
                st["failures"].append(("d-minimum", Orows, p, min_both, len(Hp)))
            if min_prec_target is not None and min_prec_target < len(Hp):
                st["precision_only_cheaper"] += 1
    st["n_failures"] = len(st["failures"])
    st["failures"] = st["failures"][:5]
    return st


# -- fixture: counterexample to the explicit-edge variant -----------------------------
def prop2_counterexample():
    """Gold covers a<u, b<u, a<p, b<p (u, p incomparable). Remove p; reinsert it
    with the single NON-gold relation u<p."""
    from .posets import (algorithm1, count_linext, ext_metrics, incident_covers,
                         linexts, retained_induced)
    a, b, u, p = 0, 1, 2, 3
    n = 4
    O = {(a, u), (b, u), (a, p), (b, p)}
    R = retained_induced(n, O, p)
    C = set(R) | {(u, p)}
    target = (a, b, u, p)
    from .posets import closure, is_extension
    m = ext_metrics(n, C, O)
    lost = [e for e in linexts(n, O) if not is_extension(e, C)]
    return dict(retained=sorted(R), added=[(u, p)], closure_C=sorted(closure(n, C)),
                implies_a_p=(a, p) in closure(n, C), implies_b_p=(b, p) in closure(n, C),
                target_preserved=is_extension(target, C), metrics=m,
                lost_gold_extensions=lost, n_added_nongold=1,
                gold_incident_covers=sorted(incident_covers(n, O, p)),
                algorithm1_added=[e for _, e in algorithm1(n, O, p)[1]],
                nO=count_linext(n, O))
