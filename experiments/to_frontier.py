"""Cost-precision layers above the certified minimum on EVERY pooled instance
(certified_frontier of cost_layers, run on every instance with an exact minimum cost).

For each instance with an exact minimum cost c*: enumerate all target-valid
repairs of cost c*, c*+1, c*+2 (model cap and time limit per layer recorded),
evaluate precision at the target length and held-out recall.  A layer that is
complete, unsampled and exactly evaluated is CERTIFIED; statements of the form
"no repair of cost <= c reaches precision t" are made only from certified
layers, while "a repair of cost c reaches precision t" needs only a witness.

Run:  python -m experiments.to_frontier [workers]
"""
import json
import multiprocessing as mp
import os
import signal
import sys
import time

from . import cost_layers

OUT = "results/to_frontier.jsonl"
LAYER = dict(model_cap=20000, time_limit=900, extra_layers=2, eval_cap=400, per_case_timeout_s=3 * 3600)


class _Timeout(Exception):
    pass


def _work(name):
    signal.signal(signal.SIGALRM, lambda s, f: (_ for _ in ()).throw(_Timeout()))
    signal.alarm(LAYER["per_case_timeout_s"])
    t0 = time.time()
    try:
        orig = cost_layers.repairs_at_cost
        cost_layers.repairs_at_cost = lambda d, t, c, kmax: orig(d, t, c, kmax, model_cap=LAYER["model_cap"], time_limit=LAYER["time_limit"])
        rec = cost_layers.certified_frontier(name, extra_layers=LAYER["extra_layers"], eval_cap=LAYER["eval_cap"])
        rec["stage"] = "ok" if "layers" in rec else rec.get("status", "failed")
    except _Timeout:
        rec = dict(name=name, stage="timeout")
    except Exception as e:  # noqa: BLE001
        rec = dict(name=name, stage="error", error=f"{type(e).__name__}: {str(e)[:200]}")
    finally:
        signal.alarm(0)
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


if __name__ == "__main__":
    names = set()
    for f in ("to_selector_ipc.jsonl", "to_selector_ipc_large.jsonl", "to_selector_ipc_coreguided.jsonl"):
        p = f"results/{f}"
        if os.path.exists(p):
            names |= {r["name"] for r in map(json.loads, open(p)) if r["stage"] == "ok" and r.get("exact_cost")}
    done = {json.loads(l)["name"] for l in open(OUT)} if os.path.exists(OUT) else set()
    todo = sorted(names - done)
    print(len(todo), "instances", flush=True)
    with open(OUT, "a") as f, mp.Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 6, maxtasksperchild=1) as pool:
        for rec in pool.imap_unordered(_work, todo):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(rec["name"], rec["stage"], rec.get("label"), rec["seconds"], flush=True)
