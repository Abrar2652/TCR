"""Verify two candidate lists against target-only pools that were re-solved with the full solver status.

The archived multiplan records came from code that dropped the enumeration flag (see
tests/test_solve_pool_flag.py).  Two lists depended on whole-pool completeness:

  full55   cohort instances whose M* was enumerated and evaluated completely (archived
           robust_cohort2.full_eval)
  svr21    instances where no member of M* accepts both example plans and M* was recorded as
           complete (select_vs_resolve.jsonl: kept == 0 and mstar_complete)

Tuple 0 of demo_seeds.jsonl re-solves every cohort instance with the published seeds and records
the solver's own status (global certificate, enumeration exhausted, cap reached, interrupted,
fallback).  An instance is confirmed if the re-solved k0 pool is complete, has the archived size,
was evaluated in full (full55), and reproduces the archived gw_L.

Run:  python -m experiments.verify_lists     -> results/verify_lists.json
"""
from __future__ import annotations

import json

from . import multiplan_repair as mr
from .agg_multiplan import _in_c2, _teacher, complete_of

OUT = "results/verify_lists.json"


def main():
    MP = {r["name"]: r for r in map(json.loads, open(mr.OUT)) if r.get("stage") == "ok"}
    c2 = {n for n, r in MP.items() if _in_c2(r)}
    t0 = {r["name"]: r for r in map(json.loads, open("results/demo_seeds.jsonl"))
          if r.get("tuple") == 0 and r.get("stage") == "ok"}
    svr = {r["name"]: r for r in map(json.loads, open("results/select_vs_resolve.jsonl"))
           if r.get("stage") == "ok"}
    old_k0 = {n: _teacher(MP[n], 0) for n in c2}
    full55 = sorted(n for n in c2 if complete_of(old_k0[n]) and old_k0[n]["evaluated"] == old_k0[n]["pool_size"])
    svr21 = sorted(n for n, r in svr.items() if n in c2 and r.get("n_consistent_in_mstar", 1) == 0
                   and r.get("mstar_complete"))
    out = {"n_cohort": len(c2), "n_resolved": len(c2 & set(t0))}
    for tag, names, need_full in (("full55", full55, True), ("svr21", svr21, False)):
        rows = []
        for n in names:
            new = (t0.get(n) or {}).get("arms", {}).get("k0")
            if new is None:
                rows.append(dict(name=n, status="not_resolved"))
                continue
            o = old_k0[n]
            ok = (new["complete"] and new["enum_exhausted"] and not new["enum_cap_reached"]
                  and not new["fallback_used"] and new["global_certified"] and new["pool_size"] == o["pool_size"]
                  and (not need_full or new["evaluated"] == new["pool_size"])
                  and abs(new["gw_L"] - o["gw_L"]) < 1e-9)
            rows.append(dict(name=n, status="confirmed" if ok else "not_confirmed",
                             pool_old=o["pool_size"], pool_new=new["pool_size"], evaluated=new["evaluated"],
                             exhausted=new["enum_exhausted"], cap=new["enum_cap_reached"],
                             interrupted=new["enum_interrupted"], certified=new["global_certified"],
                             gw_old=o["gw_L"], gw_new=new["gw_L"]))
        out[tag] = dict(n=len(names), confirmed=sum(r["status"] == "confirmed" for r in rows),
                        not_confirmed=[r for r in rows if r["status"] != "confirmed"], rows=rows)
    json.dump(out, open(OUT, "w"), indent=1)
    print({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "rows"}) for k, v in out.items()})


if __name__ == "__main__":
    main()
