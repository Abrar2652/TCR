"""How many of the benchmark's sibling plans stay inside the target alphabet?

For every instance that multiplan_repair finished with a sibling arm, re-read the same
sibling plans (same filter as multiplan_repair: other plans of the same problem that the
gold domain accepts) and count those whose actions all lie in the target plan's alphabet
Sigma_{pi*}.  Plans that use other actions only constrain methods that target pruning
removes, which is why siblings constrain fewer of the methods that matter at length L.

Writes results/sibling_alphabet.json.
Run:  python -m experiments.sibling_alphabet [workers]
"""
from __future__ import annotations

import glob
import json
import multiprocessing as mp
import os
import sys

from tcr.cfg.membership import accepts
from tcr.data.sas_adapter import load_instance, parse_plan, parse_sas

from .to_audit import ROOT, restrict_alphabet

IN = "results/multiplan_repair.jsonl"
OUT = "results/sibling_alphabet.json"


def count(name):
    d = f"{ROOT}/{name}"
    inst = load_instance(d, name=name)
    alpha = set(inst.target)
    model = parse_sas(f"{d}/out-fuzzed.sas")
    n = inside = 0
    for sd in sorted(glob.glob(os.path.dirname(d) + "/plan-*")):
        if sd != d and os.path.exists(sd + "/plan"):
            try:
                w = parse_plan(sd + "/plan", model)
            except KeyError:
                continue
            if accepts(restrict_alphabet(inst.gold, set(w)), w):
                n += 1
                inside += set(w) <= alpha
    return dict(name=name, n_siblings=n, inside_target_alphabet=inside)


def run(workers=8):
    recs = [json.loads(l) for l in open(IN)]
    names = sorted(r["name"] for r in recs if r.get("stage") == "ok" and r.get("siblings"))
    with mp.Pool(workers) as pool:
        rows = pool.map(count, names, chunksize=1)
    out = dict(n_instances=len(rows), n_siblings=sum(r["n_siblings"] for r in rows),
               inside_target_alphabet=sum(r["inside_target_alphabet"] for r in rows), rows=rows)
    json.dump(out, open(OUT, "w"), indent=1)
    return out


if __name__ == "__main__":
    o = run(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
    print(o["n_instances"], o["n_siblings"], o["inside_target_alphabet"])
