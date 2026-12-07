"""Where does the imprecision of minimum-cost repairs come from?  (gold structure census)

For every pruned flawed method m (target-pruned grammar = the repair input), compare with
its gold version (same method id; gold = flawed + re-inserted removals):
  intact       no removal in m
  in_alpha     every removed action of m is in the target alphabet (insertions can restore it)
  off_alpha    some removed action of m lies OUTSIDE the target alphabet: in the gold grammar
               restricted to the target alphabet the method cannot occur, so in the pruned view
               it is SPURIOUS (a deletion manufactured it).
Also: the gold restriction's insertion cost in the extended edit space (in-alphabet insertions
+ one OFF per off_alpha method), and the generator-weighted validity at L of oracle repairs:
  flawed_plus_off   pruned flawed with only the off_alpha methods disabled (target need not be accepted)
  gold_restricted   (sanity: must be 1)
Run:  python -m experiments.imprecision_sources [workers]
"""
from __future__ import annotations

import json
import multiprocessing as mp
import random
import statistics
import sys

from tcr.cfg.membership import accepts
from tcr.core.types import Domain, Method
from tcr.data.sas_adapter import load_instance
from tcr.repair.prune import prune_for_plan

from .cegis_repair import OFF
from .to_audit import ROOT, Labeler, restrict_alphabet
from .to_exact import PCFG

OUT = "results/imprecision_sources.jsonl"


def _gw(d, lab, L, n=200, seed=9001):
    if not d.methods:
        return None
    pc = PCFG(d, L + 2)
    if pc.length_prob(L) <= 0:
        return None
    rng = random.Random(seed)
    return statistics.mean(lab(pc.sample(L, rng)) for _ in range(n))


def census(name):
    inst = load_instance(f"{ROOT}/{name}", name=name)
    T, L = inst.target, len(inst.target)
    alpha = set(T)
    pf = prune_for_plan(inst.flawed, T)
    gold = {m.mid: m for m in inst.gold.methods}
    lab = Labeler(inst.gold, alpha)
    cls, gold_cost, ms_off, ms_gold = {}, 0, [], []
    for m in pf.methods:
        g = gold[m.mid]
        removed = list(g.body)
        for x in m.body:           # multiset difference (flawed body is a subsequence of gold body)
            removed.remove(x)
        if not removed:
            c = "intact"
        elif all(x in alpha for x in removed):
            c = "in_alpha"
            gold_cost += len(removed)
        else:
            c = "off_alpha"
            gold_cost += 1
        cls[c] = cls.get(c, 0) + 1
        ms_off.append(m if c != "off_alpha" else Method(m.mid, m.head, m.body + (OFF,)))
        ms_gold.append(g if c != "off_alpha" else Method(m.mid, m.head, m.body + (OFF,)))
    full = lambda ms: restrict_alphabet(Domain(pf.primitives | {OFF}, pf.compounds, tuple(ms), pf.initial), alpha)
    d_off, d_gold = full(ms_off), full(ms_gold)
    return dict(name=name, L=L, n_methods=len(pf.methods), classes=cls, gold_cost=gold_cost,
                gw_flawed=_gw(pf, lab, L), gw_flawed_plus_off=_gw(d_off, lab, L),
                off_accepts_target=bool(d_off.methods) and accepts(d_off, T),
                gw_gold_restricted=_gw(d_gold, lab, L), gold_accepts_target=accepts(d_gold, T))


def _work(name):
    try:
        return census(name)
    except Exception as e:  # noqa: BLE001
        return dict(name=name, error=f"{type(e).__name__}: {e}"[:300])


if __name__ == "__main__":
    names = [json.loads(l)["name"] for l in open("results/to_selector_exec.jsonl")
             if json.loads(l)["stage"] == "ok"]
    with mp.Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 16) as p, open(OUT, "w") as f:
        for r in p.imap_unordered(_work, sorted(names)):
            f.write(json.dumps(r) + "\n")
            f.flush()
