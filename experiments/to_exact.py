"""Exact and properly-defined estimators for totally-ordered (CFG) repairs.

The original pipeline reports one number ("sampled, length-matched escaping-edges
precision").  This module separates the quantities that number was conflated
with, and provides exact computation on enumerable cases:

  generator-weighted validity   P(gold accepts w | w ~ repaired generator, |w|=L)
  uniform distinct-string prec. |Lang_L(rep) ∩ L(gold)| / |Lang_L(rep)|
  escaping-edges precision      Munoz-Gama & Carmona etc_P over a prefix automaton
  held-out gold recall          fraction of held-out gold positives rep accepts
  original statistic            the dedup-of-rejection-sample ratio (earlier estimator)

GENERATOR.  The repaired "generator" is the PCFG obtained by expanding the
leftmost compound with a method chosen UNIFORMLY among that compound's methods
(this is what ``run_ipc_overgeneralization._rand_derive`` does).  Its string
distribution is derivation-weighted: a string with 99 derivations is 99 times as
likely as an equally-deep string with one.
"""
from __future__ import annotations

import math
import random

import numpy as np

from tcr.cfg.membership import accepts
from tcr.core.types import Domain


class TooLarge(Exception):
    pass


# ---------------------------------------------------------------- language
def bounded_language(domain: Domain, N: int, cap: int = 200_000) -> dict:
    """sym -> frozenset of terminal strings of length <= N derivable from sym.

    Independent of the Earley recognizer: a plain least-fixed-point over sets of
    strings (handles epsilon productions, unit cycles and recursion).  Raises
    TooLarge if more than ``cap`` strings would be stored.
    """
    lang = {c: set() for c in domain.compounds}
    by_head = {}
    for m in domain.methods:
        by_head.setdefault(m.head, []).append(m)
    prims = domain.primitives
    changed = True
    total = 0
    while changed:
        changed = False
        for head, ms in by_head.items():
            if head not in lang:
                continue
            tgt = lang[head]
            for m in ms:
                partial = {()}
                for s in m.body:
                    if s in prims:
                        partial = {w + (s,) for w in partial if len(w) < N}
                    else:
                        sl = lang.get(s, ())
                        if not sl:
                            partial = set()
                            break
                        nxt = set()
                        for w in partial:
                            room = N - len(w)
                            for v in sl:
                                if len(v) <= room:
                                    nxt.add(w + v)
                        partial = nxt
                        if len(partial) > cap:
                            raise TooLarge
                    if not partial:
                        break
                new = partial - tgt
                if new:
                    tgt |= new
                    total += len(new)
                    changed = True
                    if total > cap:
                        raise TooLarge
    return {k: frozenset(v) for k, v in lang.items()}


def language_at(domain: Domain, L: int, cap: int = 200_000):
    """Distinct strings of length exactly L, or None if not enumerable in cap."""
    try:
        full = bounded_language(domain, L, cap)[domain.initial]
    except TooLarge:
        return None
    return frozenset(w for w in full if len(w) == L)


def language_upto(domain: Domain, N: int, cap: int = 200_000):
    try:
        return bounded_language(domain, N, cap)[domain.initial]
    except TooLarge:
        return None


# ------------------------------------------------------------ PCFG weights
class PCFG:
    """Uniform-method-choice PCFG view of a Domain with exact length marginals.

    W[A][n] = P(a random derivation from A terminates with a length-n string),
    for n <= N; computed as a least fixed point (iterated to tolerance).
    """

    def __init__(self, domain: Domain, N: int, tol: float = 1e-13, max_iter: int = 5000):
        self.d = domain
        self.N = N
        self.by_head = {}
        for m in domain.methods:
            self.by_head.setdefault(m.head, []).append(m)
        self.term = np.zeros(N + 1)
        if N >= 1:
            self.term[1] = 1.0
        W = {c: np.zeros(N + 1) for c in domain.compounds}
        self.iters = 0
        for it in range(max_iter):
            delta = 0.0
            for A, ms in self.by_head.items():
                if A not in W:
                    continue
                acc = np.zeros(N + 1)
                for m in ms:
                    acc += self._conv_body(m.body, W)
                acc /= len(ms)
                d = float(np.max(np.abs(acc - W[A])))
                if d > delta:
                    delta = d
                W[A] = acc
            self.iters = it + 1
            if delta < tol:
                break
        self.W = W
        self.converged = delta < tol
        self._suf = {}

    def _vec(self, s, W):
        if s in self.d.primitives:
            return self.term
        return W.get(s, np.zeros(self.N + 1))

    def _conv_body(self, body, W):
        v = np.zeros(self.N + 1)
        v[0] = 1.0
        for s in body:
            v = np.convolve(v, self._vec(s, W))[: self.N + 1]
            if not v.any():
                break
        return v

    def length_prob(self, n: int) -> float:
        return float(self.W[self.d.initial][n]) if n <= self.N else float("nan")

    def termination_mass(self) -> float:
        """Probability mass on strings of length <= N (rest: longer or divergent)."""
        return float(self.W[self.d.initial].sum())

    def _suffixes(self, m):
        s = self._suf.get(m.mid)
        if s is None:
            k = len(m.body)
            s = [None] * (k + 1)
            v = np.zeros(self.N + 1)
            v[0] = 1.0
            s[k] = v
            for i in range(k - 1, -1, -1):
                v = np.convolve(self._vec(m.body[i], self.W), v)[: self.N + 1]
                s[i] = v
            self._suf[m.mid] = s
        return s

    def sample(self, L: int, rng: random.Random, max_steps: int = 200_000):
        """One draw from the generator conditional on |w| = L (None if P=0).

        Exact conditional sampling (no rejection): equals the distribution of the
        original rejection sampler without its step/length truncation.
        """
        if L > self.N or self.W[self.d.initial][L] <= 0:
            return None
        out = []
        stack = [(self.d.initial, L)]
        steps = 0
        prims = self.d.primitives
        while stack:
            steps += 1
            if steps > max_steps:
                return None
            sym, n = stack.pop()
            if sym in prims:
                out.append(sym)
                continue
            ms = self.by_head[sym]
            ws = [float(self._suffixes(m)[0][n]) for m in ms]
            tot = sum(ws)
            r = rng.random() * tot
            acc = 0.0
            mi = len(ms) - 1
            for i, w in enumerate(ws):
                acc += w
                if r < acc:
                    mi = i
                    break
            m = ms[mi]
            suf = self._suffixes(m)
            rem = n
            alloc = []
            for i, s in enumerate(m.body):
                v = self._vec(s, self.W)
                nxt = suf[i + 1]
                cand = [(float(v[a] * nxt[rem - a]), a) for a in range(rem + 1) if v[a] > 0 and nxt[rem - a] > 0]
                tot2 = sum(c for c, _ in cand)
                r2 = rng.random() * tot2
                acc2 = 0.0
                a_pick = cand[-1][1]
                for c, a in cand:
                    acc2 += c
                    if r2 < acc2:
                        a_pick = a
                        break
                alloc.append((s, a_pick))
                rem -= a_pick
            for item in reversed(alloc):
                stack.append(item)
        return tuple(out)


def weighted_language(domain: Domain, N: int, tol: float = 1e-15, max_iter: int = 2000, cap: int = 50_000):
    """Exact generator string distribution on strings of length <= N:
    dict string -> probability (fixed-point; exact for acyclic grammars)."""
    P = {c: {} for c in domain.compounds}
    by_head = {}
    for m in domain.methods:
        by_head.setdefault(m.head, []).append(m)
    prims = domain.primitives
    for _ in range(max_iter):
        delta = 0.0
        for A, ms in by_head.items():
            if A not in P:
                continue
            acc = {}
            for m in ms:
                part = {(): 1.0 / len(ms)}
                for s in m.body:
                    nxt = {}
                    if s in prims:
                        for w, pw in part.items():
                            if len(w) < N:
                                nxt[w + (s,)] = nxt.get(w + (s,), 0.0) + pw
                    else:
                        for w, pw in part.items():
                            room = N - len(w)
                            for v, pv in P.get(s, {}).items():
                                if len(v) <= room:
                                    k = w + v
                                    nxt[k] = nxt.get(k, 0.0) + pw * pv
                    part = nxt
                    if len(part) > cap:
                        raise TooLarge
                    if not part:
                        break
                for w, pw in part.items():
                    acc[w] = acc.get(w, 0.0) + pw
            old = P[A]
            for w, pw in acc.items():
                d = abs(pw - old.get(w, 0.0))
                if d > delta:
                    delta = d
            P[A] = acc
        if delta < tol:
            break
    return P[domain.initial]


# --------------------------------------------------------------- statistics
def wilson(k: int, n: int, z: float = 1.959964):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def zero_error_upper(n: int, conf: float = 0.95):
    """One-sided upper bound on the error rate after n error-free iid draws
    (the 'rule of three' exact form)."""
    return None if n == 0 else 1 - (1 - conf) ** (1 / n)


def exact_generator_validity(rep: Domain, gold: Domain, L: int, N: int | None = None):
    """Exact generator-weighted validity at length L (enumerable cases)."""
    dist = weighted_language(rep, L if N is None else N)
    mass = {w: p for w, p in dist.items() if len(w) == L}
    tot = sum(mass.values())
    if tot <= 0:
        return None
    return sum(p for w, p in mass.items() if accepts(gold, w)) / tot


def exact_distinct_precision(rep: Domain, gold: Domain, L: int, cap: int = 200_000):
    lang = language_at(rep, L, cap)
    if lang is None:
        return None
    if not lang:
        return dict(n=0, valid=0, precision=None)
    v = sum(1 for w in lang if accepts(gold, w))
    return dict(n=len(lang), valid=v, precision=v / len(lang))


def sampled_generator_validity(rep: Domain, gold: Domain, L: int, n: int, seed: int, pcfg: PCFG | None = None):
    """n iid conditional draws (repeats RETAINED); returns counts and yield."""
    pc = pcfg or PCFG(rep, L)
    rng = random.Random(seed)
    if pc.length_prob(L) <= 0:
        return dict(n=0, valid=0, estimate=None, length_prob=0.0, distinct=0, dup_rate=None)
    draws = [pc.sample(L, rng) for _ in range(n)]
    draws = [d for d in draws if d is not None]
    cache = {}
    valid = 0
    for d in draws:
        if d not in cache:
            cache[d] = accepts(gold, d)
        valid += cache[d]
    lo, hi = wilson(valid, len(draws))
    return dict(n=len(draws), valid=valid, estimate=valid / len(draws) if draws else None,
                ci95=(lo, hi), length_prob=pc.length_prob(L), distinct=len(cache),
                distinct_valid=sum(cache.values()),
                dup_rate=1 - len(cache) / len(draws) if draws else None)


def original_statistic(rep: Domain, gold: Domain, L: int, seed: int, n: int = 300):
    """The set-based statistic of tcr.experiments.run_ipc_overgeneralization (imported
    unchanged; called "original" in the records): rejection-
    sample up to 10,000 unconditional derivations, keep length-L strings in a SET
    until it holds n distinct strings, report the gold-accepted fraction of the
    set.  Neither generator-weighted (repeats dropped) nor uniform over distinct
    strings (high-probability strings enter first; capped at n)."""
    from tcr.experiments.run_ipc_overgeneralization import _precision_len

    p, v, k = _precision_len(rep, gold, L, seed=seed, n=n)
    return dict(estimate=p, valid=v, n_distinct=k)


# ------------------------------------------------- escaping-edges precision
END = "$END"


def escaping_edges_precision(model_lang, log, weights=None):
    """etc_P (Munoz-Gama & Carmona 2010) with model given as a finite language.

    States are prefixes of LOG traces.  For a prefix s, A_T(s) = symbols x such
    that s+x is a prefix of some model string, plus END if s itself is a model
    string.  Observed(s) = symbols following s in the log (END if a log trace
    ends at s).  Escaping E(s) = A_T(s) - Observed(s).  Each log trace
    contributes its states from the empty prefix up to and including the full
    trace (the END decision), until it first leaves the model (non-fitting
    remainder is skipped and counted).

        etc_P = 1 - sum_s w(s)|E(s)| / sum_s w(s)|A_T(s)|

    ``weights``: trace -> multiplicity (default 1 each).
    Returns dict(precision, escaping, enabled, nonfitting_traces).
    """
    model_pref = {}
    for w in model_lang:
        for i in range(len(w)):
            model_pref.setdefault(w[:i], set()).add(w[i])
        model_pref.setdefault(w, set()).add(END)
    obs = {}
    for t in log:
        for i in range(len(t)):
            obs.setdefault(t[:i], set()).add(t[i])
        obs.setdefault(t, set()).add(END)
    esc = en = 0.0
    nonfit = 0
    for t in log:
        wgt = 1.0 if weights is None else weights[t]
        fit = True
        for i in range(len(t) + 1):
            s = t[:i]
            if s not in model_pref:
                fit = False
                break
            A = model_pref[s]
            esc += wgt * len(A - obs[s])
            en += wgt * len(A)
            if i < len(t) and t[i] not in A:
                fit = False
                break
        if not fit:
            nonfit += 1
    return dict(precision=(1 - esc / en) if en else None, escaping=esc, enabled=en,
                nonfitting_traces=nonfit)
