"""Hidden-gold precedence learner under explicit information budgets.

ISOLATION.  ``HiddenGold`` is the only object that holds the gold order.  A
learner receives exactly: the number of occurrences and their action labels, the
retained order R, the identity of the reinserted occurrence p, and one target
extension.  Every access to the evaluator is logged (kind, payload, answer), so
privileged access cannot happen silently; ``evaluate`` is called only after the
learner has committed its output.

HYPOTHESES.  Incident-order hypotheses h = (D, U): D ⊆ retained occurrences that
must precede p, U ⊆ those that must follow p; D is down-closed and U up-closed in
R (so distinct pairs are distinct closures).  Target-compatibility: D lies before
p and U after p in the target.  Under the 'induced' deletion semantics we also
require D x U ⊆ R (the hypothesis may not create new relations between retained
occurrences); under 'explicit' deletion that restriction is dropped because the
deletion itself may have forgotten such relations.

QUERIES.  A binary validity query submits one legal extension (a linear
extension of R with p placed anywhere) and receives valid / invalid.  Its answer
depends only on the set B of occurrences placed before p, so queries are
identified with ideals B of R.

POLICIES (identical prior, pool and budget):
  disagreement   the query whose answer splits the surviving hypotheses most evenly
  random_dist    a uniformly random query on which survivors disagree
  passive        a uniformly random legal extension (may be uninformative)
SEPARATE REGIME:
  edge_teacher   the answer to an invalid extension is a violated incident cover
                 (tie policy: smallest pair in sorted order); cost 1 per call,
                 including the calls that return "valid".
"""
from __future__ import annotations

import random
import time

from . import posets as P


class HiddenGold:
    def __init__(self, n, O, p, labels=None):
        self._n, self._O, self._p = n, P.closure(n, O), p
        self._labels = labels
        self.log = []

    # ---- interfaces a learner may call
    def label(self, ext):
        ans = P.is_extension(ext, self._O)
        self.log.append(("label", tuple(ext), ans))
        return ans

    def violated_cover(self, ext):
        Hp = sorted(P.incident(P.covers(self._n, self._O), self._p))
        pos = {x: i for i, x in enumerate(ext)}
        viol = [(x, y) for x, y in Hp if pos[x] > pos[y]]
        ans = viol[0] if viol else None
        self.log.append(("edge", tuple(ext), ans))
        return ans

    # ---- evaluation only (after the learner has committed)
    def evaluate(self, C):
        m = P.ext_metrics(self._n, C, self._O)
        m["exact"] = P.closure(self._n, C) == self._O
        return m

    def n_queries(self, kind=None):
        return sum(1 for k, _, _ in self.log if kind is None or k == kind)


def _masks(n, R, p):
    """below[x], above[x]: bitmasks of R-predecessors / successors of x."""
    c = P.closure_rows(P.rows_from_pairs(n, R))
    above = list(c)
    below = [0] * n
    for x in range(n):
        for y in range(n):
            if c[x] >> y & 1:
                below[y] |= 1 << x
    return below, above


def hypotheses(n, R, p, target, semantics="induced", cap=200_000):
    """Enumerate (D, U) bitmask pairs.  Returns (list, truncated_flag)."""
    below, above = _masks(n, R, p)
    pos = {x: i for i, x in enumerate(target)}
    before = [x for x in range(n) if x != p and pos[x] < pos[p]]
    after = [x for x in range(n) if x != p and pos[x] > pos[p]]

    def closed_sets(elems, need):  # need[x]: mask that must be inside the set if x is
        out = [0]
        for x in elems:
            out += [s | 1 << x for s in out]
        allowed = sum(1 << x for x in elems)
        return [s for s in out if all((need[x] & ~s) == 0 for x in elems if s >> x & 1)], allowed

    if len(before) > 16 or len(after) > 16:
        return [], True
    Ds, _ = closed_sets(before, below)
    Us, _ = closed_sets(after, above)
    hyps = []
    trunc = False
    for D in Ds:
        for U in Us:
            if semantics == "induced":
                ok = True
                d = D
                while d and ok:
                    x = (d & -d).bit_length() - 1
                    d &= d - 1
                    if U & ~above[x]:
                        ok = False
                if not ok:
                    continue
            hyps.append((D, U))
            if len(hyps) >= cap:
                return hyps, True
    return hyps, trunc


def ideals(n, R, p, cap=50_000):
    """All ideals B (down-closed subsets of retained occurrences)."""
    below, _ = _masks(n, R, p)
    elems = [x for x in range(n) if x != p]
    out = [0]
    for x in _topo_order(elems, below):
        out += [s | 1 << x for s in out if (below[x] & ~s) == 0]
        if len(out) > cap:
            return None
    return out


def _topo_order(elems, below):
    return sorted(elems, key=lambda x: bin(below[x]).count("1"))


def ext_from_ideal(n, R, p, B):
    """A concrete legal extension: ideal B (topologically sorted), p, the rest."""
    below, _ = _masks(n, R, p)
    order = _topo_order([x for x in range(n) if x != p], below)
    return tuple([x for x in order if B >> x & 1] + [p] + [x for x in order if not B >> x & 1])


def h_accepts(h, B, allmask):
    D, U = h
    return (D & ~B) == 0 and (U & B) == 0


def to_order(n, R, p, h):
    D, U = h
    return frozenset(R) | {(x, p) for x in range(n) if D >> x & 1} | {(p, x) for x in range(n) if U >> x & 1}


def safe_order(n, R, p, hyps):
    """Relations common to all surviving hypotheses (recall-safe output)."""
    D = U = -1
    for d, u in hyps:
        D &= d
        U &= u
    return to_order(n, R, p, (D if hyps else 0, U if hyps else 0))


def run_binary(n, R, p, target, gold: HiddenGold, policy, budget, rng, semantics="induced"):
    """Binary-label learner. Returns dict with survivors, queries, timings."""
    t0 = time.time()
    hyps, trunc = hypotheses(n, R, p, target, semantics)
    idl = ideals(n, R, p)
    allmask = sum(1 << x for x in range(n) if x != p)
    n0 = len(hyps)
    stop = "budget"
    q = 0
    history = [list(hyps)]
    sampled_queries = False
    if idl is None or len(idl) * max(1, len(hyps)) > 4_000_000:
        sampled_queries = True
    while q < budget:
        if len(hyps) <= 1:
            stop = "identified"
            break
        if policy == "passive":
            ext = _random_extension(n, R, rng)
            B = 0
            for x in ext:
                if x == p:
                    break
                B |= 1 << x
        else:
            pool = idl if not sampled_queries else [_ideal_of(_random_extension(n, R, rng), p) for _ in range(400)]
            best, cands = -1, []
            for B in pool:
                a = sum(1 for h in hyps if h_accepts(h, B, allmask))
                s = min(a, len(hyps) - a)
                if s == 0:
                    continue
                if policy == "random_dist":
                    cands.append(B)
                elif s > best:
                    best, cands = s, [B]
            if not cands:
                stop = "exhausted"
                break
            B = rng.choice(cands) if policy == "random_dist" else cands[0]
            ext = ext_from_ideal(n, R, p, B)
        ans = gold.label(ext)
        q += 1
        hyps = [h for h in hyps if h_accepts(h, B, allmask) == ans]
        history.append(list(hyps))
    else:
        if len(hyps) <= 1:
            stop = "identified"
    return dict(survivors=hyps, history=history, n_hyp0=n0, queries=q, stop=stop, truncated=trunc,
                sampled_queries=sampled_queries, seconds=time.time() - t0)


def _ideal_of(ext, p):
    B = 0
    for x in ext:
        if x == p:
            break
        B |= 1 << x
    return B


def _random_extension(n, R, rng):
    """Uniformly random linear extension of R on all n occurrences (p free).
    Exact uniform sampling via the subset-DP counts."""
    c = P.closure_rows(P.rows_from_pairs(n, R))
    cache = {}

    def cnt(S):
        if S == 0:
            return 1
        v = cache.get(S)
        if v is None:
            v = 0
            for m in range(n):
                if S >> m & 1 and not (c[m] & S):
                    v += cnt(S ^ (1 << m))
            cache[S] = v
        return v

    S = (1 << n) - 1
    rev = []
    while S:
        opts = [m for m in range(n) if S >> m & 1 and not (c[m] & S)]
        w = [cnt(S ^ (1 << m)) for m in opts]
        m = rng.choices(opts, weights=w)[0]
        rev.append(m)
        S ^= 1 << m
    return tuple(reversed(rev))


def run_edge_teacher(n, R, p, gold: HiddenGold):
    """Edge-revealing teacher WITHOUT an equivalence oracle: probe p at its
    earliest legal position, then at its latest; each invalid answer reveals one
    violated incident cover; a 'valid' answer on each side certifies that side.
    Uses |H_p| + 2 calls."""
    C = set(R)
    calls = 0
    for side in ("early", "late"):
        while True:
            below, above = _masks(n, C, p)
            if side == "early":
                B = below[p]
            else:
                B = sum(1 << x for x in range(n) if x != p) & ~above[p]
            # B must be an ideal of the current order restricted to retained occurrences
            ext = ext_from_ideal(n, [e for e in P.closure(n, C) if p not in e], p, B)
            e = gold.violated_cover(ext)
            calls += 1
            if e is None:
                break
            C.add(e)
    return frozenset(C), calls
