"""Selector pools under core-guided optimization: every instance without a
minimum-cost pool from ``to_selector`` / ``to_selector_large`` (solver timeouts under
branch-and-bound at 600 s, and the nine instances above 250,000 grounded methods).

Settings, recorded per record in ``pass3_config``: core-guided optimization
(asp_repair.OPT_STRATEGY = "usc"), a longer pool time limit, several solver threads.
Evaluation, feedback seeds, budgets and the dev/held-out split are those of
``to_selector``.

Run:  python -m experiments.to_selector_coreguided [workers] [threads] [pool_time_limit_s]
"""
import csv
import json
import multiprocessing as mp
import os
import sys

from . import asp_repair, to_selector
from .to_audit import BASE, csv_name

OUT = "results/to_selector_ipc_coreguided.jsonl"


def _work(name):
    rec = to_selector._work_ipc(name)
    rec["pass"] = 3
    rec["pass3_config"] = dict(strategy=asp_repair.OPT_STRATEGY, threads=asp_repair.THREADS,
                               pool_time_limit_s=to_selector.CONFIG["pool_time_limit_s"],
                               per_case_timeout_s=to_selector.CONFIG["per_case_timeout_s"])
    return rec


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    asp_repair.THREADS = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 7200
    asp_repair.OPT_STRATEGY = "usc"
    to_selector.CONFIG["pool_time_limit_s"] = limit
    to_selector.CONFIG["per_case_timeout_s"] = limit + 7200
    size = {}
    for model in ("openai-o4-mini-high", "openai-gpt-oss-120b-high"):
        for r in csv.DictReader(open(f"{BASE}/zenodo/data/raw/{csv_name(model)}")):
            if r["path"] and r["status"] != "no repair needed (skipped stage2)":
                size[r["path"]] = int(r["methods"] or 0)
    state = {}
    for f in ("to_selector_ipc.jsonl", "to_selector_ipc_large.jsonl"):
        p = f"results/{f}"
        if os.path.exists(p):
            for l in open(p):
                r = json.loads(l)
                state[r["name"]] = r["stage"]
    done = {json.loads(l)["name"] for l in open(OUT)} if os.path.exists(OUT) else set()
    todo = sorted((size[n], n) for n in size if state.get(n) != "ok" and n not in done)
    print(len(todo), "instances without a pool", flush=True)
    with open(OUT, "a") as f, mp.Pool(workers, maxtasksperchild=1) as pool:
        for rec in pool.imap_unordered(_work, [n for _, n in todo]):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(rec["name"], rec["stage"], rec.get("cost"), rec.get("pool_status"), rec.get("pool_size"), rec.get("seconds"), flush=True)
