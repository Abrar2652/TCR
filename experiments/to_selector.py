"""TO selector experiment on exact minimum-cost pools.

For each case the pool is produced by ``asp_repair.min_cost_repairs`` on the
pruned flawed grammar; every selector sees the IDENTICAL pool, cost layer and
evaluation.  Selection uses FEEDBACK seeds only; evaluation uses disjoint
HELD-OUT seeds and an independent evaluation generator (iid draws from each
candidate's own generator for precision, from the gold-pruned generator for
recall).  Pools are never mixed across cases.

Run:  python -m experiments.to_selector ipc [workers]   |   synthetic
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import signal
import statistics
import sys
import time

from tcr.cfg.membership import accepts
from tcr.data.masking import build_mask, decode_repaired_domain
from tcr.data.sas_adapter import load_instance
from tcr.repair.prune import prune_for_plan

from .asp_repair import min_cost_repairs
from .to_audit import BASE, ROOT, VERIFIED, Labeler, csv_name
from .to_exact import PCFG, language_at

CONFIG = dict(
    pool_model_cap=2000, pool_time_limit_s=600, eval_candidates_cap=300, subsample_seed=11,
    eval=dict(n_L=200, n_window_each=60, n_recall_each=60, exact_cap=20000, seed=9001),
    feedback=dict(n_teacher_positives=20, neg_cap=300, n_priv_draws=100, seed=5001,
                  query_pool_draws_per_candidate=20, query_pool_cap=600),
    budgets=[0, 1, 2, 4, 8, 16], random_policy_seeds=[0, 1, 2, 3, 4],
    split="dev if int(md5(problem),16) % 10 < 3 else heldout (variants of one problem stay together)",
    per_case_timeout_s=3000,
    primary_metric="gw_L: generator-weighted validity at the target length on held-out draws",
)


def split_of(problem):
    return "dev" if int(hashlib.md5(problem.encode()).hexdigest(), 16) % 10 < 3 else "heldout"


def _edits(w):
    w = list(w)
    out = set()
    for i in range(len(w) - 1):
        if w[i] != w[i + 1]:
            out.add(tuple(w[:i] + [w[i + 1], w[i]] + w[i + 2:]))
    for i in range(len(w)):
        if len(w) > 1:
            out.add(tuple(w[:i] + w[i + 1:]))
    return out


def _window(L):
    return [l for l in range(L - 2, L + 3) if l >= 1]


class Cand:
    def __init__(self, d, key, L):
        self.d, self.key = d, key
        self.pc = PCFG(d, L + 2)
        self._acc = {}

    def acc(self, w):
        v = self._acc.get(w)
        if v is None:
            v = self._acc[w] = accepts(self.d, w)
        return v


def evaluate(c: Cand, lab, pcg, target, L, cfg, heldout_pos):
    e = cfg["eval"]
    rng = random.Random(e["seed"])
    out = {}
    draws = [c.pc.sample(L, rng) for _ in range(e["n_L"])]
    out["gw_L"] = statistics.mean(lab(d) for d in draws)
    ws, n_sup = [], 0
    for l in _window(L):
        if c.pc.length_prob(l) > 0:
            n_sup += 1
            ws.append(statistics.mean(lab(c.pc.sample(l, rng)) for _ in range(e["n_window_each"])))
    out["gw_window_mean"] = statistics.mean(ws)
    out["window_supported_lengths"] = n_sup
    lang = language_at(c.d, L, e["exact_cap"])
    out["exact_distinct_L"] = (sum(lab(w) for w in lang) / len(lang)) if lang else None
    out["exact_n_L"] = len(lang) if lang is not None else None
    out["recall"] = statistics.mean(c.acc(w) for w in heldout_pos) if heldout_pos else None
    return out


def _expected(vals, idxs):
    xs = [vals[i] for i in idxs if vals[i] is not None]
    return statistics.mean(xs) if xs else None


def _argmax(scores):
    m = max(scores)
    return [i for i, s in enumerate(scores) if s == m]


def run_case(name, flawed, gold, target, pf=None, pg=None, cached=None, cfg=CONFIG, split=None):
    """cached: dict label -> repaired Domain (the cached LLM outputs), optional."""
    t0 = time.time()
    L = len(target)
    pf = pf or prune_for_plan(flawed, target)
    pg = pg or prune_for_plan(gold, target)
    rec = dict(name=name, domain=name.split("/")[0], problem=name.rsplit("/", 1)[0], L=L,
               pruned_methods=len(pf.methods), split=split or split_of(name.rsplit("/", 1)[0]))
    pool = min_cost_repairs(pf, target, cfg["pool_model_cap"], cfg["pool_time_limit_s"])
    rec.update(cost=pool["cost"], exact_cost=pool["exact_cost"], complete_pool=pool["complete_pool"],
               pool_status=pool["status"], n_models=pool["n_models"], pool_size=len(pool["repairs"]),
               pool_seconds=round(pool["seconds"], 1), duplicates_removed=pool["n_models"] - len(pool["repairs"]))
    if cached:
        rec["cached"] = {}
        keys = {k for _, k in pool["repairs"]}
        for label, rep in cached.items():
            ck = tuple(sorted((a.mid, a.body) for a, b in zip(rep.methods, pf.methods) if a.body != b.body))
            rec["cached"][label] = dict(cost=sum(len(a.body) - len(b.body) for a, b in zip(rep.methods, pf.methods)),
                                        in_pool=ck in keys, key=ck)
    if not pool["repairs"]:
        rec["stage"] = "no_pool"
        rec["seconds"] = round(time.time() - t0, 1)
        return rec
    reps = pool["repairs"]
    native_key = pool["native_first"][1]
    rec["evaluated_subsample"] = False
    if len(reps) > cfg["eval_candidates_cap"]:
        rng = random.Random(cfg["subsample_seed"])
        keep = rng.sample(range(len(reps)), cfg["eval_candidates_cap"])
        must = [i for i, (_, k) in enumerate(reps) if k == native_key or (cached and any(k == v["key"] for v in rec["cached"].values()))]
        reps = [reps[i] for i in sorted(set(keep) | set(must))]
        rec["evaluated_subsample"] = True
    cands = [Cand(d, k, L) for d, k in reps]
    rec["n_candidates_evaluated"] = len(cands)
    alphabet = set(target)
    for c in cands:
        alphabet |= set(c.d.primitives)
    lab = Labeler(gold, alphabet)
    pcg = PCFG(pg, L + 2)
    # ---- held-out gold positives (evaluation only)
    erng = random.Random(cfg["eval"]["seed"] + 1)
    heldout_pos = []
    for l in _window(L):
        if pcg.length_prob(l) > 0:
            heldout_pos += [pcg.sample(l, erng) for _ in range(cfg["eval"]["n_recall_each"])]
    heldout_pos = [w for w in heldout_pos if w is not None and w != target]
    ev = [evaluate(c, lab, pcg, target, L, cfg, heldout_pos) for c in cands]
    M = {k: [e[k] for e in ev] for k in ("gw_L", "gw_window_mean", "exact_distinct_L", "recall")}
    rec["n_heldout_pos"] = len(heldout_pos)
    rec["pool_metric_range"] = {k: [min(x for x in v if x is not None), max(x for x in v if x is not None)]
                                if any(x is not None for x in v) else None for k, v in M.items()}
    rec["n_distinct_gw_L_values"] = len({round(x, 6) for x in M["gw_L"]})
    # ---- feedback material (teacher; counted)
    fb = cfg["feedback"]
    frng = random.Random(fb["seed"])
    n_labels = {}
    tl = [w for w in sorted(_edits(target)) if not lab(w)]
    n_labels["target_local"] = len(_edits(target))
    teacher_pos = []
    for _ in range(fb["n_teacher_positives"]):
        ls = [l for l in _window(L) if pcg.length_prob(l) > 0]
        w = pcg.sample(frng.choice(ls), frng)
        if w is not None and w != target:
            teacher_pos.append(w)
    teacher_pos = sorted(set(teacher_pos))
    overlap = len(set(teacher_pos) & set(heldout_pos))
    novel = [w for w in heldout_pos if w not in set(teacher_pos)]
    M["recall_novel"] = [statistics.mean(c.acc(w) for w in novel) if novel else None for c in cands]
    rec["n_heldout_pos_novel"] = len(novel)
    bd_all = set()
    for w in teacher_pos:
        bd_all |= _edits(w)
    bd_all = sorted(bd_all)
    frng.shuffle(bd_all)
    bd_all = bd_all[: 3 * fb["neg_cap"]]
    bd = [w for w in bd_all if not lab(w)][: fb["neg_cap"]]
    n_labels["branch_diverse"] = len(bd_all)
    rec["feedback"] = dict(n_target_local_neg=len(tl), n_teacher_pos=len(teacher_pos), n_branch_diverse_neg=len(bd),
                           teacher_pos_overlap_with_heldout_pos=overlap, labels_spent=n_labels)

    def rej(c, negs):
        return sum(not c.acc(w) for w in negs) / len(negs) if negs else 0.0

    sel = {}
    allidx = list(range(len(cands)))
    sel["uniform"] = allidx
    nat = [i for i, c in enumerate(cands) if c.key == native_key]
    sel["native_first"] = nat or allidx
    sel["target_local_neg"] = _argmax([rej(c, tl) for c in cands])
    sel["branch_diverse_neg"] = _argmax([rej(c, bd) for c in cands])
    pos_acc = [sum(c.acc(w) for w in teacher_pos) for c in cands]
    sel["branch_diverse_pos_then_neg"] = _argmax([(pa, rej(c, bd)) for pa, c in zip(pos_acc, cands)])
    prng = random.Random(fb["seed"] + 2)
    priv = []
    for c in cands:
        dr = [c.pc.sample(L, prng) for _ in range(fb["n_priv_draws"])]
        priv.append(statistics.mean(lab(d) for d in dr))
    sel["privileged_gold_structural"] = _argmax(priv)
    sel["oracle_ceiling_gw_L"] = _argmax(M["gw_L"])
    if cached:
        for label, v in rec["cached"].items():
            idx = [i for i, c in enumerate(cands) if c.key == v["key"]]
            if idx:
                sel[f"cached_{label}"] = idx
            v.pop("key")
    rec["selectors"] = {s: dict(tie_size=len(ix), **{k: _expected(M[k], ix) for k in M}) for s, ix in sel.items()}
    # ---- limited-information regime: bounded binary validation queries
    qrng = random.Random(fb["seed"] + 3)
    Q = set()
    for c in cands:
        for _ in range(fb["query_pool_draws_per_candidate"]):
            Q.add(c.pc.sample(L, qrng))
    Q.discard(None)
    Q = sorted(Q)
    qrng.shuffle(Q)
    Q = Q[: fb["query_pool_cap"]]
    vec = [[c.acc(w) for c in cands] for w in Q]
    rec["query_pool"] = dict(n=len(Q), n_splitting=sum(0 < sum(v) < len(v) for v in vec))

    def simulate(policy, rng):
        score = [0] * len(cands)
        asked = set()
        res = {}
        for b in range(0, max(cfg["budgets"]) + 1):
            if b in cfg["budgets"]:
                lead = _argmax(score)
                res[str(b)] = dict(tie_size=len(lead), queries=len(asked), **{k: _expected(M[k], lead) for k in M})
            if b == max(cfg["budgets"]) or len(asked) == len(Q):
                continue
            lead = _argmax(score)
            rem = [qi for qi in range(len(Q)) if qi not in asked]
            if policy == "disagreement":
                best, pick = -1, None
                for qi in rem:
                    a = sum(vec[qi][i] for i in lead)
                    s = min(a, len(lead) - a)
                    if s > best:
                        best, pick = s, qi
                if best <= 0:        # leaders agree everywhere: fall back to any globally splitting query
                    for qi in rem:
                        a = sum(vec[qi])
                        if 0 < a < len(cands):
                            pick = qi
                            break
            else:
                pick = rng.choice(rem)
            asked.add(pick)
            y = lab(Q[pick])
            for i in range(len(cands)):
                score[i] += vec[pick][i] == y
        for b in cfg["budgets"]:
            res.setdefault(str(b), res[str(max(int(k) for k in res))])
        return res

    rec["limited"] = dict(disagreement=simulate("disagreement", None),
                          passive_random=[simulate("random", random.Random(100 + s)) for s in cfg["random_policy_seeds"]])
    rec["labeler"] = dict(n_labeled=len(lab.cache), spot_checked=lab.spot_checked, spot_disagree=lab.spot_disagree)
    rec["stage"] = "ok"
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


class _Timeout(Exception):
    pass


def _work_ipc(name):
    signal.signal(signal.SIGALRM, lambda s, f: (_ for _ in ()).throw(_Timeout()))
    signal.alarm(CONFIG["per_case_timeout_s"])
    t0 = time.time()
    try:
        inst = load_instance(f"{ROOT}/{name}", name=name)
        pf = prune_for_plan(inst.flawed, inst.target)
        cached = {}
        for model in ("openai-o4-mini-high", "openai-gpt-oss-120b-high"):
            lp = f"{BASE}/zenodo/data/model_runs/{model}/{name.replace('/', '_')}/llm_processed.txt"
            if os.path.exists(lp):
                rep = decode_repaired_domain(pf, build_mask(pf), open(lp).read())
                if accepts(rep, inst.target):
                    cached[model.split("-")[1] if "o4" in model else "gpt-oss"] = rep
        rec = run_case(name, inst.flawed, inst.gold, inst.target, pf=pf, cached=cached)
    except _Timeout:
        rec = dict(name=name, domain=name.split("/")[0], stage="timeout", seconds=round(time.time() - t0, 1))
    except Exception as e:  # noqa: BLE001
        rec = dict(name=name, domain=name.split("/")[0], stage="error", error=f"{type(e).__name__}: {str(e)[:200]}")
    finally:
        signal.alarm(0)
    return rec


def run_ipc(n_workers=8, out="results/to_selector_ipc.jsonl", max_methods=20000, limit=None):
    import multiprocessing as mp
    names = {}
    for model in ("openai-o4-mini-high", "openai-gpt-oss-120b-high"):
        for r in csv.DictReader(open(f"{BASE}/zenodo/data/raw/{csv_name(model)}")):
            if r["path"] and r["status"] != "no repair needed (skipped stage2)":
                names[r["path"]] = int(r["methods"] or 0)
    done = {json.loads(l)["name"] for l in open(out)} if os.path.exists(out) else set()
    f = open(out, "a")
    todo = []
    for n, k in sorted(names.items(), key=lambda x: x[1]):
        if n in done:
            continue
        if k > max_methods:
            f.write(json.dumps(dict(name=n, domain=n.split("/")[0], stage="excluded_gold_too_large", gold_methods=k)) + "\n")
            continue
        todo.append(n)
    f.flush()
    if limit:
        todo = todo[:limit]
    with mp.Pool(n_workers, maxtasksperchild=2) as pool:
        for rec in pool.imap_unordered(_work_ipc, todo):
            f.write(json.dumps(rec) + "\n")
            f.flush()
    f.close()


def run_synthetic(out="results/to_selector_synthetic.jsonl", n_per_family=20, seed=7):
    from tcr.data.synthetic import generate_suite
    from tcr.htn.corrupt import build_instances
    insts = build_instances(generate_suite(n_per_family, base_seed=seed))
    with open(out, "w") as f:
        for inst in insts:
            fam = inst.metadata["family"]
            rec = run_case(f"{fam}/{inst.name}", inst.flawed, inst.gold, inst.target,
                           pf=inst.flawed, pg=inst.gold, split="synthetic")
            rec["family"] = fam
            f.write(json.dumps(rec) + "\n")
            f.flush()


if __name__ == "__main__":
    if sys.argv[1] == "ipc":
        run_ipc(int(sys.argv[2]) if len(sys.argv) > 2 else 8, limit=int(sys.argv[3]) if len(sys.argv) > 3 else None)
    else:
        run_synthetic()
