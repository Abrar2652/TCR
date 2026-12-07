"""Supplementary TO analysis of the scored audit cases:

  * exact precision and recall over ALL lengths <= L+2 on cases whose bounded
    languages are enumerable (the 'broader bounded range on exact cases');
  * recall restricted to EXECUTABLE gold solutions of the pruned scope;
  * recall on the benchmark's own sibling plans of the same problem (independent,
    executable gold solutions with a different trace origin), with the repair
    ported onto the full flawed domain by method id;
  * validator check: the target plan is executable and reaches the goal.
"""
from __future__ import annotations

import glob
import json
import os
import signal
import sys
import time

from tcr.cfg.membership import accepts
from tcr.core.types import Domain
from tcr.data.masking import build_mask, decode_repaired_domain
from tcr.data.sas_adapter import load_instance, parse_plan, parse_sas
from tcr.repair.prune import prune_for_plan

from .sas_exec import execute, parse_exec
from .to_audit import BASE, ROOT, Labeler, restrict_alphabet
from .to_exact import language_upto

CAP = 20000


def case(model, name):
    t0 = time.time()
    inst = load_instance(f"{ROOT}/{name}", name=name)
    L = len(inst.target)
    pf = prune_for_plan(inst.flawed, inst.target)
    pg = prune_for_plan(inst.gold, inst.target)
    rep = decode_repaired_domain(pf, build_mask(pf), open(
        f"{BASE}/zenodo/data/model_runs/{model}/{name.replace('/', '_')}/llm_processed.txt").read())
    ex = parse_exec(f"{ROOT}/{name}/out-fuzzed.sas")
    rec = dict(model=model, name=name, domain=name.split("/")[0], problem=name.rsplit("/", 1)[0], L=L)
    rec["gold_restoration_cost_scope"] = sum(len(inst.gold.method_by_id(m.mid).body) - len(m.body) for m in pf.methods)
    rec["llm_cost"] = sum(len(a.body) - len(b.body) for a, b in zip(rep.methods, pf.methods))
    e, g, _ = execute(ex, inst.target)
    rec["target_executable"], rec["target_goal"] = bool(e), bool(g)
    lab = Labeler(inst.gold, set(inst.target) | set(rep.primitives))
    lr = language_upto(rep, L + 2, CAP)
    lg = language_upto(pg, L + 2, CAP)
    rec["broad_enumerable"] = lr is not None and lg is not None
    if rec["broad_enumerable"]:
        valid = sum(lab(w) for w in lr)
        gs = [w for w in lg if w != inst.target]
        sol = [w for w in gs if all(execute(ex, w)[:2])]
        rec.update(n_rep=len(lr), n_rep_valid=valid, broad_precision=valid / len(lr) if lr else None,
                   n_gold_scope=len(gs), n_gold_scope_accepted=sum(accepts(rep, w) for w in gs),
                   n_gold_scope_solutions=len(sol), n_gold_scope_solutions_accepted=sum(accepts(rep, w) for w in sol),
                   n_rep_solutions=sum(1 for w in lr if all(execute(ex, w)[:2])),
                   n_rep_solutions_valid=sum(1 for w in lr if all(execute(ex, w)[:2]) and lab(w)))
    # sibling plans (same problem, other plan-k directories)
    prob_dir = os.path.dirname(f"{ROOT}/{name}")
    sm = parse_sas(f"{ROOT}/{name}/out-fuzzed.sas")
    by_mid = {m.mid: m for m in rep.methods}
    full_rep = Domain(inst.flawed.primitives, inst.flawed.compounds,
                      tuple(by_mid.get(m.mid, m) for m in inst.flawed.methods), inst.flawed.initial)
    sib = []
    for d in sorted(glob.glob(f"{prob_dir}/plan-*")):
        if os.path.abspath(d) == os.path.abspath(f"{ROOT}/{name}"):
            continue
        try:
            w = parse_plan(f"{d}/plan", sm)
        except Exception:  # noqa: BLE001
            sib.append(dict(dir=os.path.basename(d), parse_error=True))
            continue
        if w == inst.target:
            continue
        alpha = set(w)
        e2, g2, _ = execute(ex, w)
        sib.append(dict(dir=os.path.basename(d), executable=bool(e2), goal=bool(g2),
                        gold=accepts(restrict_alphabet(inst.gold, alpha), w),
                        flawed=accepts(restrict_alphabet(inst.flawed, alpha), w),
                        repaired_full=accepts(restrict_alphabet(full_rep, alpha), w),
                        over_pruned_alphabet=alpha <= set(rep.primitives)))
    rec["siblings"] = sib
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


class _T(Exception):
    pass


def _work(a):
    model, name = a
    signal.signal(signal.SIGALRM, lambda s, f: (_ for _ in ()).throw(_T()))
    signal.alarm(900)
    try:
        return case(model, name)
    except _T:
        return dict(model=model, name=name, domain=name.split("/")[0], stage="timeout")
    except Exception as e:  # noqa: BLE001
        return dict(model=model, name=name, domain=name.split("/")[0], stage="error", error=repr(e)[:200])
    finally:
        signal.alarm(0)


def run(n_workers=8, out="results/to_broad.jsonl"):
    import multiprocessing as mp
    todo = []
    for model in ("openai-o4-mini-high", "openai-gpt-oss-120b-high"):
        for l in open(f"results/to_audit/{model}.jsonl"):
            r = json.loads(l)
            if r["stage"] == "scored":
                todo.append((r.get("gold_methods", 0), model, r["name"]))
    done = {(json.loads(l)["model"], json.loads(l)["name"]) for l in open(out)} if os.path.exists(out) else set()
    todo = [(m, n) for _, m, n in sorted(todo) if (m, n) not in done]
    with open(out, "a") as f, mp.Pool(n_workers, maxtasksperchild=4) as pool:
        for rec in pool.imap_unordered(_work, todo):
            f.write(json.dumps(rec) + "\n")
            f.flush()
    summarize(out)


def summarize(out="results/to_broad.jsonl"):
    recs = [json.loads(l) for l in open(out)]
    res = {}
    for model in sorted({r["model"] for r in recs}):
        rs = [r for r in recs if r["model"] == model and "siblings" in r]
        en = [r for r in rs if r.get("broad_enumerable")]
        sib = [s for r in rs for s in r["siblings"] if not s.get("parse_error")]
        m = lambda xs: (sum(xs) / len(xs)) if xs else None
        res[model] = dict(
            n_cases=len(rs), not_completed=sum(1 for r in recs if r["model"] == model and "siblings" not in r),
            target_executable_and_goal=sum(r["target_executable"] and r["target_goal"] for r in rs),
            broad_exact=dict(
                n=len(en), mean_precision=m([r["broad_precision"] for r in en if r["broad_precision"] is not None]),
                pooled_precision=dict(numerator=sum(r["n_rep_valid"] for r in en), denominator=sum(r["n_rep"] for r in en)),
                mean_recall_scope=m([r["n_gold_scope_accepted"] / r["n_gold_scope"] for r in en if r["n_gold_scope"]]),
                n_with_scope_positives=sum(1 for r in en if r["n_gold_scope"]),
                mean_recall_scope_solutions=m([r["n_gold_scope_solutions_accepted"] / r["n_gold_scope_solutions"] for r in en if r["n_gold_scope_solutions"]]),
                n_with_scope_solutions=sum(1 for r in en if r["n_gold_scope_solutions"]),
                pooled_member_given_repaired_solution=dict(numerator=sum(r["n_rep_solutions_valid"] for r in en),
                                                           denominator=sum(r["n_rep_solutions"] for r in en)),
                cases_with_a_nonmember_solution=sum(1 for r in en if r["n_rep_solutions"] > r["n_rep_solutions_valid"])),
            siblings=dict(n=len(sib), executable_and_goal=sum(s["executable"] and s["goal"] for s in sib),
                          gold_accepts=sum(s["gold"] for s in sib), flawed_accepts=sum(s["flawed"] for s in sib),
                          repaired_full_accepts=sum(s["repaired_full"] for s in sib),
                          newly_accepted_by_repair=sum(s["repaired_full"] and not s["flawed"] for s in sib),
                          broken_by_repair=sum(s["flawed"] and not s["repaired_full"] for s in sib),
                          over_pruned_alphabet=sum(s["over_pruned_alphabet"] for s in sib),
                          cases_with_siblings=sum(1 for r in rs if any(not s.get("parse_error") for s in r["siblings"]))))
    json.dump(res, open("results/to_broad_summary.json", "w"), indent=1)
    return res


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
    print(json.dumps(json.load(open("results/to_broad_summary.json")), indent=1))
