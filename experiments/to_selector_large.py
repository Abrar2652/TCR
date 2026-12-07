"""Selector pools for large grounded domains: instances that ``to_selector`` skips
because the grounded domain has more than 20,000 methods (their pruned grammars are
small).  Instances above 250,000 grounded methods are handled by
``to_selector_coreguided``.  Same solver settings, seeds and evaluation as ``to_selector``."""
import csv
import json
import multiprocessing as mp
import sys

from .to_audit import BASE, csv_name
from .to_selector import _work_ipc

if __name__ == "__main__":
    first = [json.loads(l) for l in open("results/to_selector_ipc.jsonl")]
    todo = sorted((r["gold_methods"], r["name"]) for r in first
                  if r["stage"] == "excluded_gold_too_large" and r["gold_methods"] <= 250000)
    out = "results/to_selector_ipc_large.jsonl"
    import os
    done = {json.loads(l)["name"] for l in open(out)} if os.path.exists(out) else set()
    names = [n for _, n in todo if n not in done]
    with open(out, "a") as f, mp.Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 6, maxtasksperchild=2) as pool:
        for rec in pool.imap_unordered(_work_ipc, names):
            rec["pass"] = 2
            f.write(json.dumps(rec) + "\n")
            f.flush()
