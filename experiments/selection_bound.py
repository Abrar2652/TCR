"""Proposition C (query complexity of limited-feedback selection): reference
implementation used by the tests.  A pool is a 0/1 matrix ``classes[j][q]``
(behaviour class j accepts query q), all rows distinct."""
from __future__ import annotations

from functools import lru_cache


def greedy_halving(classes, y):
    """Ask the query that splits the alive classes most evenly; keep the classes
    that agree with the answer.  Returns (alive, n_queries, status)."""
    alive, asked = list(range(len(classes))), 0
    nq = len(classes[0]) if classes else 0
    while len(alive) > 1:
        best, pick = 0, None
        for q in range(nq):
            a = sum(classes[j][q] for j in alive)
            s = min(a, len(alive) - a)
            if s > best:
                best, pick = s, q
        if pick is None:
            break
        asked += 1
        nxt = [j for j in alive if classes[j][pick] == y[pick]]
        if not nxt:
            return [], asked, "unrealizable_detected"
        alive = nxt
    return alive, asked, "separated"


def optimal_worst_case_depth(classes):
    """Exact minimum over adaptive strategies of the worst-case number of
    queries needed to identify the class (realizable case).  Exponential DP."""
    nq = len(classes[0])

    @lru_cache(maxsize=None)
    def depth(alive):
        if len(alive) <= 1:
            return 0
        best = None
        for q in range(nq):
            yes = tuple(j for j in alive if classes[j][q])
            no = tuple(j for j in alive if not classes[j][q])
            if not yes or not no:
                continue
            d = 1 + max(depth(yes), depth(no))
            if best is None or d < best:
                best = d
        return best

    return depth(tuple(range(len(classes))))
