"""Repairs at a fixed insertion cost and certified cost-precision layers (c*, c*+1, ...).

repairs_at_cost enumerates repairs with exactly `cost` insertions (ASP, capped);
certified_frontier evaluates precision and recall per cost layer on one instance.
"""
from __future__ import annotations

import json
import os
import random
import statistics
import sys
import time

import clingo

from tcr.cfg.membership import accepts
from tcr.data.sas_adapter import load_instance
from tcr.repair.prune import prune_for_plan

from .asp_repair import PROGRAM, _apply, _facts, min_cost_repairs
from .to_audit import ROOT, Labeler
from .to_exact import PCFG, language_at


def repairs_at_cost(domain, target, cost, kmax, model_cap=1500, time_limit=240):
    facts, mids, inv = _facts(domain, target, kmax)
    prog = PROGRAM.replace("#minimize { 1,M,S,J : ins(M,S,J,_) }.",
                           f":- #count {{ M,S,J : ins(M,S,J,_) }} != {cost}.")
    ctl = clingo.Control(["--warn=none", "0", "--project=show"])
    ctl.add("base", [], facts + prog)
    ctl.ground([("base", [])])
    models = []

    def on_model(m):
        models.append([(a.arguments[0].number, a.arguments[1].number, a.arguments[2].number, a.arguments[3].name)
                       for a in m.symbols(shown=True)])
        return len(models) < model_cap

    with ctl.solve(on_model=on_model, async_=True) as h:
        fin = h.wait(time_limit)
        if not fin:
            h.cancel()
            h.wait()
        res = h.get()
    seen = {}
    for atoms in models:
        d, key = _apply(domain, mids, inv, atoms)
        seen.setdefault(key, d)
    complete = bool(fin and res.exhausted and len(models) < model_cap)
    return list(seen.items()), complete


def certified_frontier(name, extra_layers=2, eval_cap=400):
    inst = load_instance(f"{ROOT}/{name}", name=name)
    L = len(inst.target)
    pf = prune_for_plan(inst.flawed, inst.target)
    pg = prune_for_plan(inst.gold, inst.target)
    base = min_cost_repairs(pf, inst.target, time_limit=300)
    if not base["exact_cost"]:
        return dict(name=name, status="min_cost_not_certified")
    c0 = base["cost"]
    lab = Labeler(inst.gold, set(inst.target) | set(pf.primitives))
    pcg = PCFG(pg, L + 2)
    rng = random.Random(4242)
    pos = [pcg.sample(l, rng) for l in range(max(1, L - 2), L + 3) if pcg.length_prob(l) > 0 for _ in range(60)]
    pos = [w for w in pos if w is not None and w != inst.target]
    layers = []
    for c in range(c0, c0 + extra_layers + 1):
        t0 = time.time()
        reps, complete = repairs_at_cost(pf, inst.target, c, kmax=max(c, 2))
        sub = reps
        sampled = False
        if len(reps) > eval_cap:
            sub = random.Random(5).sample(reps, eval_cap)
            sampled = True
        pts = []
        for key, d in sub:
            lang = language_at(d, L, 20000)
            if lang:
                prec, exact = sum(lab(w) for w in lang) / len(lang), True
            else:
                pc = PCFG(d, L)
                r2 = random.Random(77)
                dr = [pc.sample(L, r2) for _ in range(200)]
                prec, exact = statistics.mean(lab(x) for x in dr), False
            rec = statistics.mean(accepts(d, w) for w in pos) if pos else None
            pts.append(dict(precision=prec, exact=exact, recall=rec))
        layers.append(dict(cost=c, n_repairs=len(reps), complete=complete, evaluated=len(sub), sampled=sampled,
                           all_exact=all(p["exact"] for p in pts),
                           max_precision=max(p["precision"] for p in pts) if pts else None,
                           min_precision=min(p["precision"] for p in pts) if pts else None,
                           mean_precision=statistics.mean(p["precision"] for p in pts) if pts else None,
                           max_precision_recall_ge_0p5=max([p["precision"] for p in pts if p["recall"] is not None and p["recall"] >= 0.5], default=None),
                           max_precision_recall_1=max([p["precision"] for p in pts if p["recall"] is not None and p["recall"] >= 1.0], default=None),
                           max_recall=max([p["recall"] for p in pts if p["recall"] is not None], default=None),
                           recall_at_max_precision=max([p["recall"] for p in pts if p["precision"] == max(q["precision"] for q in pts) and p["recall"] is not None], default=None),
                           seconds=round(time.time() - t0, 1)))
    certified = all(l["complete"] and not l["sampled"] and l["all_exact"] for l in layers)
    front, best = [], -1
    for l in layers:
        if l["max_precision"] is not None and l["max_precision"] > best + 1e-12:
            best = l["max_precision"]
            front.append([l["cost"], l["max_precision"]])
    thr = {str(t): next((l["cost"] for l in layers if l["max_precision"] is not None and l["max_precision"] >= t), None)
           for t in (0.5, 0.9, 1.0)}
    thr_r = {str(t): next((l["cost"] for l in layers if l["max_precision_recall_1"] is not None and l["max_precision_recall_1"] >= t), None)
             for t in (0.5, 0.9, 1.0)}
    n_gold_scope = sum(len(a.body) - len(b.body) for a, b in zip(
        [inst.gold.method_by_id(m.mid) for m in pf.methods], pf.methods))
    return dict(name=name, L=L, min_cost=c0, gold_restoration_cost_on_pruned_scope=n_gold_scope,
                layers=layers, label="certified frontier" if certified else "observed tradeoff (capped/sampled layer)",
                nondominated_cost_precision=front, least_cost_reaching_precision=thr,
                least_cost_reaching_precision_with_recall_1=thr_r, n_heldout_pos=len(pos))
