"""Finite-poset machinery for the partial-order (PO) repair study.

Conventions (used throughout):
  * A method has n labeled subtask OCCURRENCES 0..n-1 (labels may repeat).
  * An order is a set of pairs (x, y) meaning "x strictly before y".
  * ``closure`` is the transitive closure; ``covers`` its transitive reduction.
  * A LINEAR EXTENSION is a permutation of the occurrences consistent with the
    order.  Its ACTION STRING is the label sequence.  Two distinct linear
    extensions can have the same action string when labels repeat, so every
    metric states its observational unit ("ext" or "str").

Relations are stored as tuples ``rows`` of n bitmasks: bit y of rows[x] set
iff x < y.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import permutations

Rows = tuple  # tuple[int, ...]


# ----------------------------------------------------------------- basics
def rows_from_pairs(n, pairs) -> Rows:
    r = [0] * n
    for x, y in pairs:
        r[x] |= 1 << y
    return tuple(r)


def pairs_from_rows(rows) -> frozenset:
    n = len(rows)
    return frozenset((x, y) for x in range(n) for y in range(n) if rows[x] >> y & 1)


def closure_rows(rows) -> Rows:
    r = list(rows)
    n = len(r)
    for k in range(n):
        bk = 1 << k
        rk = r[k]
        for i in range(n):
            if r[i] & bk:
                r[i] |= rk
    # one Warshall pass in this k-outer order is exact
    return tuple(r)


def closure(n, pairs) -> frozenset:
    return pairs_from_rows(closure_rows(rows_from_pairs(n, pairs)))


def is_acyclic_rows(closed_rows) -> bool:
    return all(not (closed_rows[i] >> i & 1) for i in range(len(closed_rows)))


def is_acyclic(n, pairs) -> bool:
    return is_acyclic_rows(closure_rows(rows_from_pairs(n, pairs)))


def covers(n, pairs) -> frozenset:
    """Transitive reduction (cover relation) of the closure of ``pairs``."""
    c = closure_rows(rows_from_pairs(n, pairs))
    out = set()
    for x in range(n):
        for y in range(n):
            if c[x] >> y & 1:
                # cover iff no z with x<z<y
                if not any((c[x] >> z & 1) and (c[z] >> y & 1) for z in range(n)):
                    out.add((x, y))
    return frozenset(out)


def count_linext(n, pairs) -> int:
    """Exact number of linear extensions (0 if cyclic). Subset DP, O(2^n n)."""
    c = closure_rows(rows_from_pairs(n, pairs))
    if not is_acyclic_rows(c):
        return 0
    succ = c

    @lru_cache(maxsize=None)
    def dp(S):
        if S == 0:
            return 1
        tot = 0
        for m in range(n):
            if S >> m & 1 and not (succ[m] & S):  # m maximal in S
                tot += dp(S ^ (1 << m))
        return tot

    return dp((1 << n) - 1)


def linexts(n, pairs):
    """All linear extensions as tuples (explicit enumeration; use n <= 9)."""
    c = closure_rows(rows_from_pairs(n, pairs))
    if not is_acyclic_rows(c):
        return []
    pred = [0] * n
    for x in range(n):
        for y in range(n):
            if c[x] >> y & 1:
                pred[y] |= 1 << x
    out = []

    def rec(placed, seq):
        if len(seq) == n:
            out.append(tuple(seq))
            return
        for m in range(n):
            if not placed >> m & 1 and (pred[m] & ~placed) == 0:
                seq.append(m)
                rec(placed | 1 << m, seq)
                seq.pop()

    rec(0, [])
    return out


def is_extension(seq, pairs) -> bool:
    pos = {x: i for i, x in enumerate(seq)}
    return all(pos[x] < pos[y] for x, y in pairs)


def action_strings(labels, exts) -> frozenset:
    return frozenset(tuple(labels[i] for i in e) for e in exts)


# -------------------------------------------------- extension-level metrics
def ext_metrics(n, C, O):
    """Extension-level precision/recall of repaired order C against gold O.

    |LE(C) ∩ LE(O)| = |LE(C ∪ O)| (zero when the union is cyclic).
    Returns dict(nC, nO, nBoth, precision, recall).
    """
    nC = count_linext(n, C)
    nO = count_linext(n, O)
    nB = count_linext(n, set(C) | set(O))
    return dict(nC=nC, nO=nO, nBoth=nB,
                precision=(nB / nC) if nC else None,
                recall=(nB / nO) if nO else None)


def str_metrics(labels, C, O):
    """Distinct-action-string precision/recall (enumerative; small n)."""
    n = len(labels)
    sC = action_strings(labels, linexts(n, C))
    sO = action_strings(labels, linexts(n, O))
    b = len(sC & sO)
    return dict(nC=len(sC), nO=len(sO), nBoth=b,
                precision=b / len(sC) if sC else None,
                recall=b / len(sO) if sO else None)


# ------------------------------------------------------ single-removal model
def incident(pairs, p) -> frozenset:
    return frozenset((x, y) for x, y in pairs if x == p or y == p)


def retained_induced(n, O, p) -> frozenset:
    """Gold order induced on the retained occurrences T minus {p}: the closure of
    O with every pair touching p dropped.  Relations that held only THROUGH p
    (a<p<b gives a<b) are retained."""
    return frozenset((x, y) for x, y in closure(n, O) if x != p and y != p)


def retained_explicit(n, E, p) -> frozenset:
    """What the ORIGINAL code does: drop the explicitly written edges touching p
    from the explicit edge list E (no closure first).  If E is a cover chain
    a<p<b this silently also forgets a<b."""
    return frozenset((x, y) for x, y in E if x != p and y != p)


def incident_covers(n, O, p) -> frozenset:
    """H_p: cover relations of the gold order incident to p."""
    return incident(covers(n, O), p)


def direct_restore(n, O, p, retained=None) -> frozenset:
    """Privileged direct construction: retained order plus all incident covers."""
    R = retained_induced(n, O, p) if retained is None else retained
    return frozenset(R) | incident_covers(n, O, p)


def find_witness(n, C, O):
    """A linear extension of C that is NOT a linear extension of O, or None.

    Reachability construction, O(n^2) after closure: pick a gold pair (x, y) not
    implied by C; then C ∪ {(y, x)} is acyclic and any topological sort of it is
    a witness.  No enumeration of LinExt(C) is required.
    """
    cc = closure_rows(rows_from_pairs(n, C))
    for (x, y) in sorted(closure(n, O)):
        if not (cc[x] >> y & 1):
            if cc[y] >> x & 1:
                # C orders them the other way: every extension of C is a witness
                return _topo(n, C)
            return _topo(n, set(C) | {(y, x)})
    return None


def _topo(n, pairs):
    c = closure_rows(rows_from_pairs(n, pairs))
    pred = [0] * n
    for x in range(n):
        for y in range(n):
            if c[x] >> y & 1:
                pred[y] |= 1 << x
    placed, seq = 0, []
    while len(seq) < n:
        for m in range(n):
            if not placed >> m & 1 and (pred[m] & ~placed) == 0:
                seq.append(m)
                placed |= 1 << m
                break
        else:
            raise ValueError("cyclic")
    return tuple(seq)


def algorithm1(n, O, p, retained=None, teacher="first"):
    """Counterexample-guided precedence recovery with the violated pair BOUND to
    the witness actually returned on that iteration (witness-bound restoration).

    Access used (all privileged): gold order O for (i) the witness search and
    (ii) the cover set H_p from which the violated edge is reported.
    Returns (C, trace) where trace is a list of (witness, added_edge).
    """
    R = retained_induced(n, O, p) if retained is None else frozenset(retained)
    Hp = sorted(incident_covers(n, O, p))
    C = set(R)
    trace = []
    while True:
        w = find_witness(n, C, O)
        if w is None:
            break
        pos = {x: i for i, x in enumerate(w)}
        viol = [(x, y) for (x, y) in Hp if pos[x] > pos[y]]
        if not viol:
            # the witness violates only a non-incident gold pair: impossible when
            # the retained order contains every non-incident cover of O
            raise AssertionError(("witness violates no incident cover", w))
        e = viol[0] if teacher == "first" else viol[-1]
        assert e not in C
        C.add(e)
        trace.append((w, e))
    return frozenset(C), trace


# --------------------------------------------------- enumeration of posets
def all_posets(n):
    """All labeled strict partial orders on n elements, as closed row tuples."""
    pairs = [(x, y) for x in range(n) for y in range(n) if x != y]
    seen = set()
    out = []

    def rec(i, cur):
        if i == len(pairs):
            c = closure_rows(rows_from_pairs(n, cur))
            if is_acyclic_rows(c) and c not in seen:
                seen.add(c)
                out.append(c)
            return
        rec(i + 1, cur)
        x, y = pairs[i]
        cur.append((x, y))
        c = closure_rows(rows_from_pairs(n, cur))
        if is_acyclic_rows(c):
            rec(i + 1, cur)
        cur.pop()

    rec(0, [])
    return out


class PermIndex:
    """Bitset view of permutations of n elements: bit k of before[x][y] is set
    iff permutation k puts x before y.  LE(C) = AND of before[x][y]."""

    def __init__(self, n):
        self.n = n
        self.perms = list(permutations(range(n)))
        self.full = (1 << len(self.perms)) - 1
        self.before = [[0] * n for _ in range(n)]
        for k, perm in enumerate(self.perms):
            pos = {x: i for i, x in enumerate(perm)}
            for x in range(n):
                for y in range(n):
                    if x != y and pos[x] < pos[y]:
                        self.before[x][y] |= 1 << k

    def le(self, pairs) -> int:
        m = self.full
        for x, y in pairs:
            m &= self.before[x][y]
        return m
