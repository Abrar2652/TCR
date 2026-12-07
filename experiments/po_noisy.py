"""Hidden-gold learner with a NOISY binary validator.

Each validity answer is flipped independently with probability eta.  Two
learners see the identical hypothesis space, query pool and noisy answers
policy-for-policy:

  bayes       posterior over hypotheses (likelihood 1-eta / eta per answer);
              query = ideal that splits the posterior mass most evenly;
              output = maximum-a-posteriori hypothesis
  eliminate   the noise-UNAWARE learner of po_learner (hard elimination, most
              even split of the survivors); when the survivors become empty it
              keeps its last non-empty set (flagged ``collapsed``)

Budgets are snapshots of one run of MAXQ queries.  Noise seeds are disjoint
from target seeds.  The true hypothesis is located only for evaluation.
"""
from __future__ import annotations

import random

import numpy as np

from . import posets as P
from .po_learner import HiddenGold, _ideal_of, _random_extension, ext_from_ideal, hypotheses, ideals, to_order

ETAS = (0.0, 0.05, 0.1, 0.2)
BUDGETS = (1, 2, 4, 8, 16, 32)
MAXQ = 32
NOISE_SEEDS = (0, 1, 2)


def run_noisy_unit(m, p, target_seed):
    n = len(m["names"])
    O = P.closure(n, m["order"])
    R = P.retained_induced(n, O, p)
    target = _random_extension(n, O, random.Random(1000 * target_seed + p))
    base = dict(domain=m["domain"], method=m["name"], file=m["file"], n=n, p=p, policy="noisy",
                is_prim=bool(m["isprim"][p]), gold_is_chain=P.count_linext(n, O) == 1)
    hyps, trunc = hypotheses(n, R, p, target, "induced")
    idl = ideals(n, R, p)
    if trunc or not hyps:
        return [dict(base, stage="skipped_hypothesis_cap")]
    if idl is None or len(idl) * len(hyps) > 4_000_000:
        rs = random.Random(99)
        idl = sorted({_ideal_of(_random_extension(n, R, rs), p) for _ in range(400)})
    D = np.array([h[0] for h in hyps], dtype=object)
    A = np.zeros((len(idl), len(hyps)), dtype=bool)
    for i, B in enumerate(idl):
        A[i] = [(d & ~B) == 0 and (u & B) == 0 for d, u in hyps]
    gold = HiddenGold(n, O, p)
    truth = [i for i, h in enumerate(hyps) if P.closure(n, to_order(n, R, p, h)) == O]
    ev = {}

    def evaluate(i):
        if i not in ev:
            e = gold.evaluate(to_order(n, R, p, hyps[i]))
            ev[i] = (e["exact"], e["precision"], e["recall"])
        return ev[i]

    true_ans = np.array([P.is_extension(ext_from_ideal(n, R, p, B), O) for B in idl])
    out = []
    for eta in ETAS:
        for ns in NOISE_SEEDS if eta > 0 else (0,):
            for learner in ("bayes", "eliminate"):
                rng = random.Random(f"{eta}-{ns}-{p}-{m['name']}")
                w = np.full(len(hyps), 1.0 / len(hyps))
                alive = np.ones(len(hyps), dtype=bool)
                collapsed = False
                snaps = {}
                for q in range(1, MAXQ + 1):
                    if learner == "bayes":
                        mass = A @ w
                        score = np.minimum(mass, 1 - mass)
                    else:
                        a = A[:, alive].sum(1)
                        score = np.minimum(a, alive.sum() - a)
                    i = int(np.argmax(score))
                    if score[i] > 1e-12:
                        ans = bool(true_ans[i]) ^ (rng.random() < eta)
                        agree = A[i] == ans
                        if learner == "bayes":
                            w = w * np.where(agree, 1 - eta if eta > 0 else 1.0, eta if eta > 0 else 1e-12)
                            w /= w.sum()
                        else:
                            nxt = alive & agree
                            if nxt.any():
                                alive = nxt
                            else:
                                collapsed = True
                    if q in BUDGETS:
                        pick = int(np.argmax(w)) if learner == "bayes" else int(np.argmax(alive))
                        ex, pr, rc = evaluate(pick)
                        snaps[str(q)] = dict(exact=bool(ex), precision=pr, recall=rc,
                                             truth_mass=float(w[truth].sum()) if learner == "bayes" and truth else None,
                                             truth_alive=bool(alive[truth].any()) if learner != "bayes" and truth else None)
                out.append(dict(base, stage="ok", eta=eta, noise_seed=ns, learner=learner, n_hyp0=len(hyps),
                                truth_in_space=bool(truth), collapsed=collapsed, by_budget=snaps))
    return out
