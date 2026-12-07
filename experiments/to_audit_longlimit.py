"""Long-limit run of the TO-audit cases that exceed the default per-case time limit
(same CONFIG as ``to_audit`` except the limit).  New records go to
to_audit/<model>.longlimit.jsonl; ``merge`` replaces the timeout rows of
to_audit/<model>.jsonl and keeps them in to_audit/<model>.default_limit_timeouts.jsonl.

Run:  python -m experiments.to_audit_longlimit MODEL [workers] [timeout_s]   |   merge MODEL
"""
import json
import multiprocessing as mp
import os
import sys

from .to_audit import _work

D = "results/to_audit"


def merge(model):
    main, retry = f"{D}/{model}.jsonl", f"{D}/{model}.longlimit.jsonl"
    new = {r["name"]: r for r in map(json.loads, open(retry))} if os.path.exists(retry) else {}
    rows = [json.loads(l) for l in open(main)]
    old = [r for r in rows if r["name"] in new and r["stage"] == "timeout"]
    if old:
        with open(f"{D}/{model}.default_limit_timeouts.jsonl", "a") as f:
            for r in old:
                f.write(json.dumps(r) + "\n")
    with open(main, "w") as f:
        for r in rows:
            if r["stage"] == "timeout" and r["name"] in new:
                r = dict(new[r["name"]], retry=True)
            f.write(json.dumps(r) + "\n")
    print(model, "replaced", len(old))


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        merge(sys.argv[2])
        sys.exit()
    model = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 13
    timeout = int(sys.argv[3]) if len(sys.argv) > 3 else 21600
    out = f"{D}/{model}.longlimit.jsonl"
    done = {json.loads(l)["name"] for l in open(out)} if os.path.exists(out) else set()
    todo = [r["name"] for r in map(json.loads, open(f"{D}/{model}.jsonl"))
            if r["stage"] == "timeout" and r["name"] not in done]
    with open(out, "a") as f, mp.Pool(workers, maxtasksperchild=1) as pool:
        for rec in pool.imap_unordered(_work, [(model, n, timeout) for n in todo]):
            rec["retry_timeout_s"] = timeout
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(rec["name"], rec["stage"], rec.get("seconds"), flush=True)
