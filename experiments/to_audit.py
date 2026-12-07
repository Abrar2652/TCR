"""Real IPC-2020 totally-ordered audit of the cached LLM repairs.

One JSON record per (pipeline, instance).  Everything predeclared in CONFIG.
Run:  python -m experiments.to_audit MODEL [n_workers]
"""
from __future__ import annotations

import csv
import json
import os
import random
import signal
import sys
import time
from collections import Counter

from tcr.cfg.membership import accepts
from tcr.core.types import Domain
from tcr.data.masking import build_mask, decode_repaired_domain, render_masked_rules
from tcr.data.sas_adapter import load_instance
from tcr.repair.prune import prune_for_plan

from .sas_exec import execute, parse_exec
from .to_exact import (PCFG, exact_distinct_precision, language_at, original_statistic,
                       wilson, zero_error_upper)

BASE = "data/zenodo_lutalo"
ROOT = f"{BASE}/socs2024-evaluation/results"
VERIFIED = "manual from_cfg verified"

# ---- predeclared before any revised result was inspected -------------------
CONFIG = dict(
    lengths="L-2..L+2 (window), all reported; primary = L; no length mixture is used "
            "for headline numbers (a uniform mixture over the supported window lengths "
            "is reported as secondary)",
    n_draws_L=800, budgets=[100, 800], seeds=[0, 1, 2, 3, 4],
    n_draws_neighbor=300, neighbor_seed=0,
    n_heldout_gold=300, heldout_seed=101,
    exact_cap=20000,
    per_case_timeout_s=1500,
    structural_ambiguity="the PRUNED FLAWED grammar (the repair input) contains a compound, "
                         "reachable from the start symbol, with >= 2 methods",
    unconditional_draws=800,
)


def csv_name(model):
    return "results_openai.csv" if "o4" in model else "results_openai_oss_120b_high.csv"


def restrict_alphabet(domain: Domain, alphabet) -> Domain:
    """Sub-grammar that is sound and complete for every string over ``alphabet``:
    drop methods mentioning another terminal, then unproductive / unreachable
    compounds.  L(result) = L(domain) ∩ alphabet*."""
    alpha = set(alphabet)
    prims = domain.primitives
    methods = [m for m in domain.methods if all((s in alpha) if s in prims else True for s in m.body)]
    productive = set()
    changed = True
    while changed:
        changed = False
        for m in methods:
            if m.head not in productive and all(s in prims or s in productive for s in m.body):
                productive.add(m.head)
                changed = True
    methods = [m for m in methods if m.head in productive and all(s in prims or s in productive for s in m.body)]
    by_head = {}
    for m in methods:
        by_head.setdefault(m.head, []).append(m)
    reach, stack = {domain.initial}, [domain.initial]
    while stack:
        for m in by_head.get(stack.pop(), ()):
            for s in m.body:
                if s not in prims and s not in reach:
                    reach.add(s)
                    stack.append(s)
    methods = [m for m in methods if m.head in reach]
    return Domain(frozenset(alpha), frozenset(reach), tuple(methods), domain.initial)


def structural_ambiguity(d: Domain):
    by_head = Counter(m.head for m in d.methods)
    heads = {}
    for m in d.methods:
        heads.setdefault(m.head, []).append(m)
    reach, stack = {d.initial}, [d.initial]
    while stack:
        for m in heads.get(stack.pop(), ()):
            for s in m.body:
                if s in d.compounds and s not in reach:
                    reach.add(s)
                    stack.append(s)
    choice = [c for c in reach if by_head.get(c, 0) >= 2]
    return dict(n_choice_compounds=len(choice), ambiguous=bool(choice), n_reachable=len(reach))


def masked_prompt_block(pf: Domain, mm, target):
    K, M = len(mm.term_to_int), len(mm.comp_to_a)
    rules = "\n".join(render_masked_rules(pf, mm))
    seq = " ".join(str(mm.term_to_int[t]) for t in target)
    return rules, seq, K, M


def check_bytes(to_cfg_path, pf, mm, target):
    """Byte-level comparison of the instance-specific part of the shipped prompt."""
    if not os.path.exists(to_cfg_path):
        return dict(available=False)
    txt = open(to_cfg_path, "rb").read().decode()
    rules, seq, K, M = masked_prompt_block(pf, mm, target)
    i = txt.find("Production rules:\n")
    j = txt.find("\n\nTarget sequence:\n")
    their_rules = txt[i + len("Production rules:\n"): j] if i >= 0 and j >= 0 else None
    their_seq = txt[j + len("\n\nTarget sequence:\n"):].split("\n")[0] if j >= 0 else None
    return dict(available=True, rules_bytes_equal=their_rules == rules,
                target_bytes_equal=their_seq == seq,
                counts_equal=(f"There are {K} terminals" in txt and f"There are {M} non-terminal" in txt),
                n_rules=len(pf.methods))


class Labeler:
    """Gold membership with a cache; uses the alphabet-restricted gold grammar
    (exact for strings over the alphabet) and spot-checks it against full gold."""

    def __init__(self, gold: Domain, alphabet, spot=6, seed=0):
        self.full = gold
        self.g = restrict_alphabet(gold, alphabet)
        self.cache = {}
        self.spot = spot
        self.spot_checked = 0
        self.spot_disagree = 0
        self.rng = random.Random(seed)

    def __call__(self, w):
        v = self.cache.get(w)
        if v is None:
            v = accepts(self.g, w) if self.g.methods else False
            self.cache[w] = v
            if self.spot_checked < self.spot and self.rng.random() < 0.2 and len(self.full.methods) <= 3000:
                self.spot_checked += 1
                self.spot_disagree += accepts(self.full, w) != v
        return v


def _binary_negative_test(pg, target, rep):
    from tcr.experiments.run_ipc_audit import _negatives
    negs = _negatives(pg, target)
    acc = sum(accepts(rep, n) for n in negs)
    return dict(n_neg=len(negs), n_accepted=acc, fails=bool(acc > 0),
                provenance="target adjacent transpositions + target single deletions + "
                           "same edits of <=120 shortest gold-pruned strings (len<=L+1); cap 300; "
                           "all rejected by gold-pruned")


def audit_case(model, name, cfg=CONFIG):
    t0 = time.time()
    rec = dict(model=model, name=name, domain=name.split("/")[0], problem=name.rsplit("/", 1)[0])
    run_dir = f"{BASE}/zenodo/data/model_runs/{model}/{name.replace('/', '_')}"
    lp = f"{run_dir}/llm_processed.txt"
    if not os.path.exists(lp):
        rec["stage"] = "no_cached_repair"
        return rec
    inst = load_instance(f"{ROOT}/{name}", name=name)
    L = len(inst.target)
    rec.update(L=L, gold_methods=len(inst.gold.methods),
               n_removals=int(inst.metadata["n_removals"]))
    pf = prune_for_plan(inst.flawed, inst.target)
    pg = prune_for_plan(inst.gold, inst.target)
    mm = build_mask(pf)
    rec["bytes"] = check_bytes(f"{run_dir}/to_cfg.txt", pf, mm, inst.target)
    rep = decode_repaired_domain(pf, mm, open(lp).read())
    rec["pruned_methods"] = len(pf.methods)
    rec["llm_cost"] = sum(len(a.body) - len(b.body) for a, b in zip(rep.methods, pf.methods))
    rec["llm_methods_changed"] = sum(a.body != b.body for a, b in zip(rep.methods, pf.methods))
    rec["llm_only_insertions"] = all(_is_subseq(b.body, a.body) for a, b in zip(rep.methods, pf.methods))
    rec["target_success"] = bool(accepts(rep, inst.target))
    rec["gold_derives_target"] = bool(accepts(pg, inst.target))
    rec["flawed_derives_target"] = bool(accepts(pf, inst.target))
    if not rec["target_success"]:
        rec["stage"] = "decoded_repair_fails_target"
        return rec
    rec["structure"] = structural_ambiguity(pf)
    rec["structure_gold_pruned"] = structural_ambiguity(pg)
    lab = Labeler(inst.gold, set(inst.target) | set(rep.primitives))
    ex = parse_exec(f"{ROOT}/{name}/out-fuzzed.sas")
    N = L + 2
    pc = PCFG(rep, N)
    pcg = PCFG(pg, N)
    rec["pcfg"] = dict(converged=pc.converged, iters=pc.iters, mass_le_N=pc.termination_mass())
    lengths = [l for l in range(L - 2, L + 3) if l >= 1]
    per_len = {}
    for l in lengths:
        e = dict(length_prob=pc.length_prob(l), gold_pruned_length_prob=pcg.length_prob(l))
        # --- exact uniform distinct-string precision (when enumerable)
        ex_d = exact_distinct_precision(rep, lab.g, l, cfg["exact_cap"]) if lab.g.methods else None
        if ex_d is not None and lab.g.methods:
            e["exact_distinct"] = ex_d
        elif ex_d is None:
            e["exact_distinct"] = None
        # --- generator-weighted validity, iid conditional draws, repeats retained
        if e["length_prob"] > 0:
            seeds = cfg["seeds"] if l == L else [cfg["neighbor_seed"]]
            n = cfg["n_draws_L"] if l == L else cfg["n_draws_neighbor"]
            runs = []
            for s in seeds:
                rng = random.Random(1000 * s + l)
                draws = [pc.sample(l, rng) for _ in range(n)]
                draws = [d for d in draws if d is not None]
                labs = [lab(d) for d in draws]
                run = dict(seed=s, n=len(draws), valid=sum(labs), distinct=len(set(draws)),
                           distinct_valid=len({d for d, v in zip(draws, labs) if v}))
                if l == L:
                    run["valid_first100"] = sum(labs[:100])
                    run["distinct_first100"] = len(set(draws[:100]))
                    if s == seeds[0]:
                        # execution-aware cross-tab on the seed-0 draws
                        tab = Counter()
                        for d, v in zip(draws, labs):
                            exe, goal, _ = execute(ex, d)
                            tab[(bool(v), bool(exe), bool(goal))] += 1
                        e["exec_crosstab"] = [dict(gold_member=k[0], executable=k[1], goal=k[2], n=c)
                                              for k, c in sorted(tab.items())]
                runs.append(run)
            e["draw_runs"] = runs
        else:
            e["draw_runs"] = []   # zero-support length: undefined, counted in coverage
        # --- held-out gold recall: iid draws from the gold-pruned generator at l,
        #     target excluded (the fitted target is never counted)
        if e["gold_pruned_length_prob"] > 0:
            rng = random.Random(cfg["heldout_seed"] * 1000 + l)
            g = [pcg.sample(l, rng) for _ in range(cfg["n_heldout_gold"])]
            g = [d for d in g if d is not None and d != inst.target]
            acc = sum(accepts(rep, d) for d in g)
            gd = set(g)
            e["heldout_gold"] = dict(n=len(g), accepted=acc, distinct=len(gd),
                                     distinct_accepted=sum(accepts(rep, d) for d in gd),
                                     all_in_full_gold=all(lab(d) for d in gd))
        else:
            e["heldout_gold"] = dict(n=0, accepted=0, distinct=0, distinct_accepted=0)
        per_len[str(l)] = e
    rec["per_length"] = per_len
    # --- unconditional draws: false-positive witness length distribution
    rng = random.Random(7)
    hist = Counter()
    big = PCFG(rep, L + 8)
    tot_mass = big.termination_mass()
    lens = list(range(0, L + 9))
    w = [big.length_prob(l) for l in lens]
    if sum(w) > 0:
        for _ in range(cfg["unconditional_draws"]):
            l = rng.choices(lens, weights=w)[0]
            d = big.sample(l, rng)
            if d is None:
                continue
            hist[(l - L, bool(lab(d)))] += 1
    rec["unconditional"] = dict(mass_within_L_plus_8=tot_mass,
                                hist=[dict(len_minus_L=k[0], gold_member=k[1], n=c) for k, c in sorted(hist.items())])
    # --- original statistic and binary negative test, recomputed
    o = original_statistic(rep, inst.gold, L, seed=1, n=300) if len(inst.gold.methods) <= 8000 else None
    rec["original_statistic"] = o
    og = None
    rec["gold_pruned_control"] = None
    try:
        from tcr.experiments.run_ipc_overgeneralization import _sample_len
        sg = _sample_len(pg, L, random.Random(2), n=300)
        rec["gold_pruned_control"] = dict(n_distinct=len(sg), valid=sum(lab(s) for s in sg))
        rec["original_ambiguous_flag"] = bool((o and o["n_distinct"] > 1) or len(sg) > 1)
    except Exception as e:  # noqa: BLE001
        rec["gold_pruned_control_error"] = repr(e)[:80]
    rec["binary_negative_test"] = _binary_negative_test(pg, inst.target, rep)
    rec["labeler"] = dict(restricted_methods=len(lab.g.methods), n_labeled=len(lab.cache),
                          spot_checked=lab.spot_checked, spot_disagree=lab.spot_disagree)
    rec["stage"] = "scored"
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def _is_subseq(sub, main):
    it = iter(main)
    return all(x in it for x in sub)


class _Timeout(Exception):
    pass


def _work(args):
    model, name, timeout = args
    signal.signal(signal.SIGALRM, lambda s, f: (_ for _ in ()).throw(_Timeout()))
    signal.alarm(timeout)
    t0 = time.time()
    try:
        rec = audit_case(model, name)
    except _Timeout:
        rec = dict(model=model, name=name, domain=name.split("/")[0], stage="timeout",
                   seconds=round(time.time() - t0, 1))
    except MemoryError:
        rec = dict(model=model, name=name, domain=name.split("/")[0], stage="memory")
    except Exception as e:  # noqa: BLE001
        rec = dict(model=model, name=name, domain=name.split("/")[0], stage="error",
                   error=f"{type(e).__name__}: {str(e)[:200]}")
    finally:
        signal.alarm(0)
    return rec


def run(model, n_workers=8, out_dir="results/to_audit", limit=None):
    import multiprocessing as mp
    os.makedirs(out_dir, exist_ok=True)
    out = f"{out_dir}/{model}.jsonl"
    rows = list(csv.DictReader(open(f"{BASE}/zenodo/data/raw/{csv_name(model)}")))
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["name"] for l in open(out)}
    f = open(out, "a")
    todo = []
    for r in rows:
        name = r["path"]
        if not name or name in done:
            continue
        if r["status"] != VERIFIED:
            f.write(json.dumps(dict(model=model, name=name, domain=name.split("/")[0],
                                    stage="not_audited", csv_status=r["status"])) + "\n")
            continue
        todo.append((int(r["methods"] or 0), name))
    f.flush()
    todo.sort()
    if limit:
        todo = todo[:limit]
    with mp.Pool(n_workers, maxtasksperchild=4) as pool:
        for rec in pool.imap_unordered(_work, [(model, n, CONFIG["per_case_timeout_s"]) for _, n in todo]):
            f.write(json.dumps(rec) + "\n")
            f.flush()
    f.close()


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8,
        limit=int(sys.argv[3]) if len(sys.argv) > 3 else None)
