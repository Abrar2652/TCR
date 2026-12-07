"""Counterexample-guided consistent repair (CGR) for TO-HTN domains.

PROBLEM.  Given the pruned flawed grammar D, the target plan pi*, a finite set P
of plans labeled valid (pi* in P) and a finite set N of plans labeled invalid,
find a minimum-cost insertion repair R with P subset of L(R) and N disjoint from L(R).

EDIT SPACE.  The incumbent's insertions of target-alphabet terminals into method
bodies, plus insertion of a primitive OUTSIDE the target alphabet.  In the
target-pruned grammar every out-of-alphabet primitive has the same effect (the
method can no longer occur in a derivation of a plan over the target alphabet),
so they are represented by one symbol ``off`` and the repaired grammar is
re-restricted to the target alphabet, exactly as pruning treats the original
domain.  Each insertion costs 1.

ENCODING.  One CYK-style chart per labeled plan over the SHARED insertion choice
atoms ins/4 (as in ``asp_repair``).  Derivability d(W,A,I,J) is defined by
positive recursion over the choice, so in every stable model it is true iff the
substring is derivable in the repaired grammar; a valid plan W adds
``:- not d(W,start,0,n)``, an invalid plan adds ``:- d(W,start,0,n)``.  Plans are
added incrementally (multi-shot clingo): only the new chart is grounded.

EXACTNESS.  As in ``asp_repair``: with at most K insertions per slot the
optimum c_K is exact once K >= c_K; the solver is rebuilt with a larger K
otherwise.  A solve interrupted by the time limit returns the best model found
and is flagged ``optimal=False``.

LOOP.  Start from a minimum-cost target-valid repair.  Draw plans from the
current repair's own generator at the target length, skip already-labeled
plans, and ask the validator.  A valid plan joins P (the current repair stays
optimal: constraints only grew and it satisfies them); an invalid plan joins N
and the repair is re-solved.  Every validator call counts as one query.
"""
from __future__ import annotations

import time

import clingo

from tcr.core.types import Domain, Method

from .to_audit import restrict_alphabet

OFF = "__off__"

BASE_PROGRAM = """
{ ins(M,S,J,T) : term(T) } 1 :- slot(M,S), J=1..kmax.
:- ins(M,S,J,_), J>1, not ins(M,S,J-1,_).
hasins(M,S,J) :- ins(M,S,J,_).
#minimize { 1,M,S,J : ins(M,S,J,_) }.
#show ins/4.
"""

WORD_PROGRAM = """
pos({w},0..{n}).
sm({w},M,S,I,0) :- slot(M,S), pos({w},I).
sm({w},M,S,I,J) :- sm({w},M,S,I,J-1), ins(M,S,J,T), tok({w},I+J-1,T), J<=kmax.
sd({w},M,S,I,I+J) :- sm({w},M,S,I,J), not hasins(M,S,J+1), pos({w},I+J).
seq({w},M,E,I,I) :- mlen(M,E), pos({w},I).
seq({w},M,E,I,J) :- eslot(M,E,S), sd({w},M,S,I,X), seq({w},M,E+1,X,J).
seq({w},M,E,I,J) :- eterm(M,E,T), tok({w},I,T), seq({w},M,E+1,I+1,J).
seq({w},M,E,I,J) :- ecomp(M,E,B), d({w},B,I,X), seq({w},M,E+1,X,J).
d({w},A,I,J) :- head(M,A), seq({w},M,0,I,J).
"""


class ConsistentRepairSolver:
    """Minimum-cost insertion repair consistent with labeled plans (multi-shot)."""

    def __init__(self, domain: Domain, alphabet, kmax: int = 3, allow_off: bool = True,
                 strategy: str = "usc", threads: int = 1):
        self.domain = domain
        self.alphabet = sorted(alphabet)
        self.allow_off = allow_off
        self.strategy = strategy
        self.threads = threads
        self.words: list[tuple[tuple, bool]] = []
        self.rebuilds = 0
        self._build(kmax)

    # ------------------------------------------------------------ program
    def _static_facts(self):
        self.tid = {t: f"t{i}" for i, t in enumerate(self.alphabet)}
        lines = [f"#const kmax={self.kmax}."]
        for t in self.alphabet:
            lines.append(f"term({self.tid[t]}).")
        if self.allow_off:
            lines.append("term(off).")
        d = self.domain
        cid = {c: f"c{i}" for i, c in enumerate(sorted(d.compounds))}
        cid[d.initial] = "start"
        for mi, m in enumerate(d.methods):
            lines.append(f"head({mi},{cid[m.head]}).")
            e = 0
            for s in range(len(m.body) + 1):
                lines.append(f"slot({mi},{s}). eslot({mi},{e},{s}).")
                e += 1
                if s < len(m.body):
                    b = m.body[s]
                    if b in d.primitives:
                        lines.append(f"eterm({mi},{e},{self.tid.get(b, 'dead')}).")
                    else:
                        lines.append(f"ecomp({mi},{e},{cid.get(b, 'deadc')}).")
                    e += 1
            lines.append(f"mlen({mi},{e}).")
        self.inv = {v: k for k, v in self.tid.items()}
        self.inv["off"] = OFF
        return "\n".join(lines)

    def _build(self, kmax):
        self.kmax = kmax
        self.ctl = clingo.Control(["--warn=none", f"-t{self.threads}"]
                                  + ([f"--opt-strategy={self.strategy}"] if self.strategy != "bb" else []))
        self.ctl.add("base", [], self._static_facts() + BASE_PROGRAM)
        self.ctl.ground([("base", [])])
        self.n_parts = 0
        words, self.words = self.words, []
        for w, positive in words:
            self.add_word(w, positive)

    def add_word(self, w, positive: bool):
        k = self.n_parts
        self.n_parts += 1
        wid = f"w{k}"
        prog = [WORD_PROGRAM.format(w=wid, n=len(w))]
        for i, t in enumerate(w):
            prog.append(f"tok({wid},{i},{self.tid.get(t, 'dead')}).")
        if positive:
            prog.append(f":- not d({wid},start,0,{len(w)}).")
        else:
            prog.append(f":- d({wid},start,0,{len(w)}).")
        self.ctl.add(f"part{k}", [], "\n".join(prog))
        self.ctl.ground([(f"part{k}", [])])
        self.words.append((tuple(w), positive))

    # ------------------------------------------------------------ solve
    def _solve_once(self, time_limit):
        best = dict(atoms=None, cost=None, optimal=False)

        def on_model(m):
            best["cost"] = m.cost[0] if m.cost else 0
            best["atoms"] = [(a.arguments[0].number, a.arguments[1].number, a.arguments[2].number,
                              a.arguments[3].name) for a in m.symbols(shown=True)]
            best["optimal"] = bool(m.optimality_proven)

        with self.ctl.solve(on_model=on_model, async_=True) as h:
            finished = h.wait(max(1.0, time_limit))
            if not finished:
                h.cancel()
                h.wait()
            res = h.get()
        best["unsat"] = bool(finished and res.unsatisfiable)
        best["optimal"] = bool(finished and res.exhausted and best["atoms"] is not None) or best["optimal"]
        best["interrupted"] = not finished
        return best

    def safe_k(self):
        """Per-slot bound that certifies global results: max(1, longest plan labeled valid).

        A slot with more than that many insertions makes its method's every expansion longer
        than every valid plan (each inserted action yields one terminal), so no valid plan's
        derivation uses the method; replacing all of the method's insertions by one switch-off
        edit keeps the repair consistent and does not raise its cost.  Hence some global optimum
        (and, if any consistent repair exists, some consistent repair) fits this bound.  Needs
        the switch-off edit; without it only cost <= K certifies."""
        if not self.allow_off:
            return None
        return max([1] + [len(w) for w, positive in self.words if positive])

    def solve(self, time_limit: float = 600.0, k_cap: int | None = 24):
        """Return dict(cost, atoms, optimal, unsat, interrupted, kmax, ...status).

        optimal               the optimum is proved at the current per-slot bound K
        global_certified      ... and it is the global optimum (cost <= K, or K >= safe_k)
        infeasible_at_k       no consistent repair within bound K
        infeasible_certified  ... and none at all (K >= safe_k)
        stop_reason           certified | interrupted | k_cap | infeasible_certified
        k_cap=None raises K up to safe_k() when needed (default 24 keeps the archived protocol)."""
        t0 = time.time()
        ks = self.safe_k()
        cap = k_cap if k_cap is not None else max(self.kmax, ks or self.kmax)
        while True:
            left = time_limit - (time.time() - t0)
            r = self._solve_once(max(1.0, left))
            if r["interrupted"]:
                break
            done_unsat = r["unsat"] and ks is not None and self.kmax >= ks
            done_opt = (not r["unsat"] and r["optimal"]
                        and (r["cost"] <= self.kmax or (ks is not None and self.kmax >= ks)))
            if done_unsat or done_opt or self.kmax >= cap:
                break
            self.rebuilds += 1
            if r["unsat"]:
                self._build(min(cap, self.kmax * 2))
            else:
                self._build(min(cap, max(r["cost"], self.kmax + 1)))
        r["kmax"] = self.kmax
        r["safe_k"] = ks
        r["infeasible_at_k"] = bool(r["unsat"])
        r["infeasible_certified"] = bool(r["unsat"] and ks is not None and self.kmax >= ks)
        r["global_certified"] = bool(r["atoms"] is not None and r["optimal"]
                                     and (r["cost"] <= self.kmax or (ks is not None and self.kmax >= ks)))
        r["stop_reason"] = ("interrupted" if r["interrupted"] else
                            "certified" if r["global_certified"] else
                            "infeasible_certified" if r["infeasible_certified"] else "k_cap")
        r["seconds"] = time.time() - t0
        return r

    # ------------------------------------------------------------ decode
    def apply(self, atoms):
        """atoms -> (restricted repaired Domain, key, n_insert, n_off)."""
        per = {}
        for mi, s, j, t in atoms:
            per.setdefault(mi, {}).setdefault(s, {})[j] = self.inv[t]
        d = self.domain
        methods = list(d.methods)
        n_off = 0
        for mi, slots in per.items():
            m = methods[mi]
            body = []
            for s in range(len(m.body) + 1):
                for j in sorted(slots.get(s, {})):
                    body.append(slots[s][j])
                    n_off += slots[s][j] == OFF
                if s < len(m.body):
                    body.append(m.body[s])
            methods[mi] = Method(m.mid, m.head, tuple(body))
        key = tuple(sorted((methods[mi].mid, methods[mi].body) for mi in per))
        full = Domain(d.primitives | {OFF}, d.compounds, tuple(methods), d.initial)
        rest = restrict_alphabet(full, set(self.alphabet))
        return rest, key, len(atoms), n_off


def enumerate_optimal(solver: "ConsistentRepairSolver", cost: int, cap: int, time_limit: float,
                      status: dict | None = None):
    """All (up to cap) distinct repairs of exactly the optimal cost under the current labels.

    Enumeration is projected on ins/4.  clingo warns that optimization under projection
    may depend on enumeration order; here every other atom is determined by the ins/4
    choice (positive recursion has a unique stable model), so each projected model is one
    full model and no optimal repair is skipped.  Tests compare with brute force.

    Returns (list of (Domain, key, n_insert, n_off), complete flag).  If ``status`` is a dict
    it receives enum_exhausted, enum_cap_reached, enum_interrupted and n_distinct."""
    ctl = solver.ctl
    ctl.configuration.solve.opt_mode = f"optN,{cost}"
    ctl.configuration.solve.models = 0
    ctl.configuration.solve.project = "show"
    seen, n = {}, [0]

    def on_model(m):
        if m.cost and m.cost[0] != cost:
            return True
        atoms = [(a.arguments[0].number, a.arguments[1].number, a.arguments[2].number,
                  a.arguments[3].name) for a in m.symbols(shown=True)]
        rep = solver.apply(atoms)
        seen.setdefault(rep[1], rep)
        n[0] += 1
        return len(seen) < cap

    with ctl.solve(on_model=on_model, async_=True) as h:
        finished = h.wait(max(1.0, time_limit))
        if not finished:
            h.cancel()
            h.wait()
        res = h.get()
    ctl.configuration.solve.opt_mode = "opt"
    ctl.configuration.solve.models = 1
    cap_reached = len(seen) >= cap
    complete = bool(finished and res.exhausted and not cap_reached)
    if status is not None:
        status.update(enum_exhausted=complete, enum_cap_reached=cap_reached, enum_interrupted=not finished,
                      n_distinct=len(seen))
    return [seen[k] for k in sorted(seen)], complete
