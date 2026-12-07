"""Non-chain partial-order benchmark (closes the gap "765 of 775 gold orders are chains").

Three sources, each reported separately and never pooled:

  methods    every method of the IPC-2020 and IPC-2023 partial-order tracks whose
             gold order is NOT a chain (>= 2 linear extensions)
  tasknets   the initial task network of every problem file of both tracks
             (the body of the implicit top method), non-chain only
  synthetic  random posets with controlled shape (random DAG at three densities,
             layered, series-parallel), n in {6, 8, 10}

A unit is (poset, removed occurrence p) with at least one gold relation incident
to p; any subtask may be removed (``is_prim`` is recorded).  Deduplication:
one record per distinct (domain, subtask names, order).  Posets above ``MAX_N``
occurrences are counted and excluded (exact hypothesis/ideal enumeration).

Run:  python -m experiments.po_nonchain census | run [workers]
"""
from __future__ import annotations

import glob
import json
import os
import random
import statistics
import sys
from collections import Counter, defaultdict

from . import posets as P
from .po_corpus import _parse, _tokenize, _walk, parse_hddl_methods

ROOTS = {"ipc2020": "data/ipc2020-domains/partial-order", "ipc2023": "data/ipc2023-domains/partial-order"}
MAX_N = 12
SEEDS = (0, 1, 2)


def _is_domain_file(path):
    head = open(path, errors="replace").read(4000).lower()
    return "(domain " in head and "(problem " not in head


def parse_tasknet(path):
    """Initial task network of a problem file: (subs [(label, task)], order) or None."""
    tree = _parse(_tokenize(open(path, errors="replace").read().lower()))
    for node in _walk(tree):
        if node and isinstance(node[0], str) and node[0] == ":htn":
            kv, i = {}, 1
            while i < len(node):
                if isinstance(node[i], str) and node[i].startswith(":"):
                    kv[node[i]] = node[i + 1] if i + 1 < len(node) else []
                    i += 2
                else:
                    i += 1
            ordered_kw = ":ordered-subtasks" in kv or ":ordered-tasks" in kv
            sb = kv.get(":ordered-subtasks", kv.get(":ordered-tasks", kv.get(":subtasks", kv.get(":tasks"))))
            subs = []
            if sb:
                for it in (sb[1:] if sb[0] == "and" else [sb]):
                    if not it:
                        continue
                    if len(it) == 2 and isinstance(it[0], str) and isinstance(it[1], list):
                        subs.append((it[0], it[1][0]))
                    else:
                        subs.append((f"_pos{len(subs)}", it[0]))
            lab = {l: k for k, (l, _) in enumerate(subs)}
            order = set()
            if ordered_kw:
                order = {(k, k + 1) for k in range(len(subs) - 1)}
            else:
                ob = kv.get(":ordering", kv.get(":order"))
                if ob:
                    for c in (ob[1:] if ob[0] == "and" else [ob]):
                        if c and c[0] == "<" and c[1] in lab and c[2] in lab:
                            order.add((lab[c[1]], lab[c[2]]))
            return subs, frozenset(order), ordered_kw
    return None


def real_posets():
    """Yield records dict(source, track, domain, file, name, names, isprim, order) and a census."""
    census = Counter()
    seen = set()
    out = []
    for track, root in ROOTS.items():
        for dom_dir in sorted(glob.glob(f"{root}/*/")):
            dom = dom_dir.rstrip("/").split("/")[-1]
            files = sorted(glob.glob(f"{dom_dir}**/*.hddl", recursive=True))
            dfiles = [f for f in files if _is_domain_file(f)]
            actions = set()
            for f in dfiles:
                try:
                    a, methods = parse_hddl_methods(f)
                except Exception:  # noqa: BLE001
                    census[f"{track}:parse_error_domain"] += 1
                    continue
                actions |= a
                for m in methods:
                    names = tuple(t for _, t in m["subs"])
                    out.append(("methods", track, dom, os.path.relpath(f, root), m["name"], names, m["order"], a))
            for f in files:
                if f in dfiles:
                    continue
                try:
                    tn = parse_tasknet(f)
                except Exception:  # noqa: BLE001
                    census[f"{track}:parse_error_problem"] += 1
                    continue
                if tn is None:
                    census[f"{track}:problem_without_htn"] += 1
                    continue
                subs, order, _ = tn
                out.append(("tasknets", track, dom, os.path.relpath(f, root), "__top", tuple(t for _, t in subs), order, actions))
    recs = []
    for source, track, dom, f, name, names, order, actions in out:
        n = len(names)
        census[f"{source}:all"] += 1
        if n < 2:
            census[f"{source}:lt2_subtasks"] += 1
            continue
        key = (source, dom, names, order)
        if key in seen:
            census[f"{source}:duplicate_structure"] += 1
            continue
        seen.add(key)
        if not P.is_acyclic(n, order):
            census[f"{source}:cyclic"] += 1
            continue
        if n > MAX_N:
            cl = P.closure(n, order)
            chain = len(cl) == n * (n - 1) // 2
            census[f"{source}:excluded_n_gt_{MAX_N}_{'chain' if chain else 'nonchain'}"] += 1
            continue
        if P.count_linext(n, order) == 1:
            census[f"{source}:chain"] += 1
            continue
        if not order:
            census[f"{source}:antichain_no_units"] += 1
            continue
        census[f"{source}:nonchain_kept"] += 1
        recs.append(dict(source=source, track=track, domain=dom, file=f, name=name, names=names,
                         isprim=tuple(t in actions for t in names), order=frozenset(order)))
    return recs, census


# ------------------------------------------------------------------- unfolded
def unfolded_posets(depth=2):
    """Derived tier: the initial task network of each problem with compound tasks
    replaced by the body of one method (the one with most subtasks, ties by name),
    up to ``depth`` levels and while the result has <= MAX_N occurrences.  The
    inserted occurrences inherit every relation of the task they replace.  This is
    the partially ordered network a planner linearizes; it is DERIVED from IPC
    structure, not a method written in a benchmark file."""
    recs, seen, census = [], set(), Counter()
    for track, root in ROOTS.items():
        for dom_dir in sorted(glob.glob(f"{root}/*/")):
            dom = dom_dir.rstrip("/").split("/")[-1]
            files = sorted(glob.glob(f"{dom_dir}**/*.hddl", recursive=True))
            dfiles = [f for f in files if _is_domain_file(f)]
            for f in files:
                if f in dfiles:
                    continue
                # the domain file of this problem: same directory, longest common prefix
                cands = [d for d in dfiles if os.path.dirname(d) == os.path.dirname(f)] or dfiles
                dfile = max(cands, key=lambda d: len(os.path.commonprefix([os.path.basename(d), os.path.basename(f)])))
                try:
                    actions, methods = parse_hddl_methods(dfile)
                    tn = parse_tasknet(f)
                except Exception:  # noqa: BLE001
                    continue
                if not tn or not tn[0]:
                    continue
                best = {}
                for mm in methods:
                    if mm["head"] and len(mm["subs"]) >= 1 and P.is_acyclic(len(mm["subs"]), mm["order"]):
                        cur = best.get(mm["head"])
                        if cur is None or (len(mm["subs"]), cur["name"]) > (len(cur["subs"]), mm["name"]):
                            best[mm["head"]] = mm
                names = [t for _, t in tn[0]]
                order = set(tn[1])
                for _ in range(depth):
                    for v in range(len(names)):
                        mm = best.get(names[v])
                        if mm is None or len(names) - 1 + len(mm["subs"]) > MAX_N:
                            continue
                        k = len(mm["subs"])
                        ids = [v] + list(range(len(names), len(names) + k - 1))
                        new = {(ids[a], ids[b]) for a, b in mm["order"]}
                        for a, b in order:
                            if a == v:
                                new |= {(i, b) for i in ids}
                            elif b == v:
                                new |= {(a, i) for i in ids}
                            else:
                                new.add((a, b))
                        sub = [t for _, t in mm["subs"]]
                        names[v] = sub[0]
                        names += sub[1:]
                        order = new
                n = len(names)
                census["unfolded:all"] += 1
                key = (dom, tuple(names), frozenset(order))
                if n < 2 or n > MAX_N or key in seen:
                    census["unfolded:duplicate_or_size"] += 1
                    continue
                seen.add(key)
                if not order or P.count_linext(n, order) == 1:
                    census["unfolded:chain_or_antichain"] += 1
                    continue
                census["unfolded:nonchain_kept"] += 1
                recs.append(dict(source="unfolded", track=track, domain=dom, file=os.path.relpath(f, root), name="__top_unfolded",
                                 names=tuple(names), isprim=tuple(t in actions for t in names), order=P.covers(n, order)))
    return recs, census


# ------------------------------------------------------------------ synthetic
def _random_dag(n, dens, rng):
    return frozenset((i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < dens)


def _layered(n, rng):
    layers, rest = [], list(range(n))
    while rest:
        k = min(len(rest), rng.randint(1, 3))
        layers.append(rest[:k])
        rest = rest[k:]
    return frozenset((a, b) for x, y in zip(layers, layers[1:]) for a in x for b in y)


def _series_parallel(n, rng):
    def build(elems):
        if len(elems) == 1:
            return set(), list(elems), list(elems)        # edges, sources, sinks
        k = rng.randint(1, len(elems) - 1)
        e1, s1, t1 = build(elems[:k])
        e2, s2, t2 = build(elems[k:])
        if rng.random() < 0.5:                             # series
            return e1 | e2 | {(a, b) for a in t1 for b in s2}, s1, t2
        return e1 | e2, s1 + s2, t1 + t2                   # parallel
    return frozenset(build(list(range(n)))[0])


def synthetic_posets(per_cell=40, seed=2026):
    rng = random.Random(seed)
    recs, seen = [], set()
    fams = [("dag_0.15", lambda n: _random_dag(n, 0.15, rng)), ("dag_0.30", lambda n: _random_dag(n, 0.30, rng)),
            ("dag_0.50", lambda n: _random_dag(n, 0.50, rng)), ("layered", lambda n: _layered(n, rng)),
            ("series_parallel", lambda n: _series_parallel(n, rng))]
    for fam, gen in fams:
        for n in (6, 8, 10):
            k = tries = 0
            while k < per_cell and tries < 5000:
                tries += 1
                cov = P.covers(n, gen(n))
                if not cov or P.count_linext(n, cov) == 1 or (fam, n, cov) in seen:
                    continue
                seen.add((fam, n, cov))
                recs.append(dict(source="synthetic", track="synthetic", domain=f"{fam}/n{n}", file="-", name=f"{fam}_n{n}_{k}",
                                 names=tuple(f"a{i}" for i in range(n)), isprim=(True,) * n, order=cov))
                k += 1
    return recs


# ----------------------------------------------------------------------- run
def _work(m):
    from .exp_po_learner import run_unit
    from .po_noisy import run_noisy_unit
    n = len(m["names"])
    out = []
    for p in range(n):
        if not P.incident(P.closure(n, m["order"]), p):
            continue
        for s in SEEDS:
            for r in run_unit(m, p, "induced", s):
                r.update(source=m["source"], track=m["track"], gold_linext=P.count_linext(n, m["order"]))
                out.append(r)
        for r in run_noisy_unit(m, p, 0):
            r.update(source=m["source"], track=m["track"])
            out.append(r)
    return out


def run(workers=16, out_dir="results"):
    import multiprocessing as mp
    real, census = real_posets()
    unf, c2 = unfolded_posets()
    census.update(c2)
    real = real + unf
    posets = real + synthetic_posets()
    json.dump(dict(census=dict(sorted(census.items())), max_n=MAX_N,
                   kept={s: sum(1 for m in posets if m["source"] == s) for s in ("methods", "tasknets", "unfolded", "synthetic")},
                   kept_per_domain=dict(Counter(f"{m['source']}:{m['track']}:{m['domain']}" for m in real))),
              open(f"{out_dir}/po_nonchain_census.json", "w"), indent=1, sort_keys=True)
    with open(f"{out_dir}/po_nonchain_runs.jsonl", "w") as f, mp.Pool(workers) as pool:
        for recs in pool.imap(_work, posets, chunksize=2):
            for r in recs:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "census":
        real, census = real_posets()
        for k, v in sorted(census.items()):
            print(k, v)
        print(Counter((m["source"], m["track"], m["domain"]) for m in real))
        print(Counter(len(m["names"]) for m in real))
        unf, c2 = unfolded_posets()
        print(dict(c2), Counter(m["domain"] for m in unf), Counter(len(m["names"]) for m in unf))
        print(sum(sum(1 for p in range(len(m["names"])) if m["isprim"][p] and P.incident(P.closure(len(m["names"]), m["order"]), p)) for m in unf), "primitive units")
    else:
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 16)
