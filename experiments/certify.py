"""Certify global results where the archived runs stopped at the per-slot bound K = 24.

ConsistentRepairSolver bounds insertions per slot by K.  A finished optimization certifies the
global optimum when cost <= K, or when K >= safe_k (the longest plan labeled valid; see
ConsistentRepairSolver.safe_k), and infeasibility at K is global when K >= safe_k.  The archived
runs capped K at 24, so two groups lack a certificate:

  sib    sibling-plan arm rows of multiplan_repair.jsonl with cost > 24 (bounded optimum only)
  noisy  mislabeled-example arm rows of label_source.jsonl (main cohort) that were infeasible at
         K = 24 with safe_k > 24, plus the two whose solve was interrupted

Each is rerun with the archived limits except that K may rise to safe_k.  Output:
results/certify.jsonl (one record per task, with the full solver status).

Run:  python -m experiments.certify [workers]      (then: python -m experiments.certify agg -> certify_summary.json)
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import signal
import sys
import time

from . import label_source as lsrc
from . import multiplan_repair as mr
from .agg_multiplan import _in_c2

OUT = "results/certify.jsonl"
SUMMARY = "results/certify_summary.json"


def tasks():
    MP = [json.loads(l) for l in open(mr.OUT)]
    c2 = {r["name"] for r in MP if r["stage"] == "ok" and _in_c2(r)}
    sib = sorted(r["name"] for r in MP if r["stage"] == "ok" and r.get("siblings")
                 and (r["siblings"].get("cost") or 0) > 24)
    noisy = []
    for r in map(json.loads, open(lsrc.OUT)):
        a = (r.get("arms") or {}).get("noisy") if r.get("stage") == "ok" else None
        if not a or r["name"] not in c2:
            continue
        bound = max(int(r["L"]) + 2, a["leak_len"])    # example plans lie in the window L +- 2
        if a["interrupted"] or (a["unsat"] and a["kmax"] < bound):
            noisy.append(r["name"])
    return [("sib", n) for n in sib] + [("noisy", n) for n in sorted(noisy)]


def run(task):
    kind, name = task
    if kind == "sib":
        mr.SIB_K_CAP = None
        rec = mr.run_case(name, arms=("siblings",))
        return dict(kind=kind, name=name, row=rec.get("siblings"))
    rec = lsrc.run_case(name, only={"noisy"}, k_cap=None)
    return dict(kind=kind, name=name, row=(rec.get("arms") or {}).get("noisy"), stage=rec.get("stage"))


def _work(task):
    signal.signal(signal.SIGALRM, lambda s, f: (_ for _ in ()).throw(mr._Timeout()))
    signal.alarm(mr.CASE_S)
    t0 = time.time()
    try:
        out = run(task)
        out["stage"] = "ok" if out.get("row") else out.get("stage", "no_row")
    except mr._Timeout:
        out = dict(kind=task[0], name=task[1], stage="timeout")
    except Exception as e:  # noqa: BLE001
        out = dict(kind=task[0], name=task[1], stage="error", error=f"{type(e).__name__}: {str(e)[:300]}")
    finally:
        signal.alarm(0)
    out["seconds"] = round(time.time() - t0, 1)
    return out


def agg():
    from .agg_multiplan import _paired, _teacher
    todo = tasks()
    got = {(r["kind"], r["name"]): r for r in map(json.loads, open(OUT))}
    out = dict(n_tasks=len(todo), n_done=sum(t in got for t in todo))
    # sibling rows: global certificate of the cost, and the sibling-arm gain with the re-solved rows
    MP = [json.loads(l) for l in open(mr.OUT)]
    old = {r["name"]: r for r in MP}
    sib = [got.get(("sib", n)) for k, n in todo if k == "sib"]
    rows = [(x["name"], x["row"], old[x["name"]]["siblings"]) for x in sib if x and x.get("stage") == "ok"]
    out["sib"] = dict(n=sum(k == "sib" for k, _ in todo), ok=len(rows),
                      certified=sum(bool(r["global_certified"]) for _, r, _ in rows),
                      cost_unchanged=sum(r["cost"] == o["cost"] for _, r, o in rows),
                      cost_max=max((r["cost"] for _, r, _ in rows), default=None),
                      enum_cap_reached=sum(bool(r["enum_cap_reached"]) for _, r, _ in rows),
                      gw_L_changed=sum(abs((r["gw_L"] or 0) - (o["gw_L"] or 0)) > 1e-9 for _, r, o in rows))
    new = {n: r for n, r, _ in rows}
    ok = [r for r in MP if r.get("stage") == "ok" and _teacher(r, 0) is not None]
    base = lambda r: _teacher(r, 0)
    f_old = lambda r: r.get("siblings") if r.get("siblings") and r["siblings"].get("gw_L") is not None else None
    f_new = lambda r: new.get(r["name"], f_old(r)) if f_old(r) is not None else None
    for tag, f in (("archived", f_old), ("certified_rows", f_new)):
        out["sib"][f"gain_{tag}"] = {k: _paired(ok, f, base, k) for k in ("gw_L", "recall")}
    # mislabeled-example rows: global infeasibility
    LS = [json.loads(l) for l in open(lsrc.OUT)]
    c2 = {r["name"] for r in MP if r["stage"] == "ok" and _in_c2(r)}
    arms = {r["name"]: r["arms"]["noisy"] for r in LS if r.get("stage") == "ok" and r["name"] in c2
            and (r.get("arms") or {}).get("noisy")}
    unsat = sorted(n for n, a in arms.items() if a.get("unsat"))
    intr = sorted(n for n, a in arms.items() if a.get("interrupted"))
    by_bound = [n for n in unsat if ("noisy", n) not in dict.fromkeys(todo)]
    res = {n: (got.get(("noisy", n)) or {}).get("row") for n in unsat + intr}
    cert = by_bound + [n for n in unsat if n not in by_bound and (res[n] or {}).get("infeasible_certified")]
    out["noisy"] = dict(n=len(arms), solved=sum(1 for a in arms.values() if a.get("gw_L") is not None),
                        unsat_at_24=len(unsat), certified_by_bound=len(by_bound), certified=len(cert),
                        unsat_feasible_above_24=sorted(n for n in unsat if (res[n] or {}).get("cost") is not None),
                        unsat_unresolved=sorted(n for n in unsat if n not in cert and (res[n] or {}).get("cost") is None),
                        interrupted=len(intr),
                        interrupted_outcome={n: ("infeasible_certified" if (res[n] or {}).get("infeasible_certified")
                                                 else "repair" if (res[n] or {}).get("cost") is not None
                                                 else "interrupted" if (res[n] or {}).get("stop_reason") == "interrupted"
                                                 else (got.get(("noisy", n)) or {}).get("stage", "missing")) for n in intr},
                        unresolved_stop={n: (res[n] or {}).get("stop_reason") for n in unsat if n not in cert})
    json.dump(out, open(SUMMARY, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1:] == ["agg"]:
        agg()
        sys.exit(0)
    todo = tasks()
    done = {(json.loads(l)["kind"], json.loads(l)["name"]) for l in open(OUT)} if os.path.exists(OUT) else set()
    todo = [t for t in todo if t not in done]
    print(len(todo), "tasks", flush=True)
    with open(OUT, "a") as f, mp.Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4, maxtasksperchild=1) as p:
        for rec in p.imap_unordered(_work, todo):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(rec["kind"], rec["name"], rec["stage"], rec["seconds"], flush=True)
