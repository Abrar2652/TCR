"""Partial-order IPC-2020 corpus: independent HDDL parse + census re-analysis.

Computes the PO census from the lifted HDDL with an
independent s-expression parser (cross-checked against the regex parser in
tcr.experiments.run_po_ipc_overaccept, called ORIGINAL below), and recomputes every aggregate under explicitly named choices:

  deletion semantics   'explicit' (drop written edges touching p; ORIGINAL code)
                       'induced'  (keep the gold order induced on the rest)
  tie distribution     uniform explicit incident-edge subsets (ORIGINAL)
                       uniform distinct closures (gold-edge-only family)
                       worst (unordered reinsertion)
                       slot tie-break (ordered-subtasks methods stay total)
  aggregation          removal-weighted, method-macro, domain-macro, leave-PCP-out
  unit                 labeled-occurrence extensions ('ext') and action strings ('str')
"""
from __future__ import annotations

import glob
import json
import os
import random
import re
import statistics
from collections import defaultdict

from . import posets as P

PO_ROOT = "data/ipc2020-domains/partial-order"


# ------------------------------------------------------------ s-expressions
def _tokenize(text):
    text = re.sub(r";[^\n]*", "", text)
    return re.findall(r"\(|\)|[^\s()]+", text)


def _parse(tokens):
    stack = [[]]
    for t in tokens:
        if t == "(":
            stack.append([])
        elif t == ")":
            x = stack.pop()
            stack[-1].append(x)
        else:
            stack[-1].append(t)
    assert len(stack) == 1, "unbalanced parentheses"
    return stack[0]


def _walk(x):
    if isinstance(x, list):
        yield x
        for y in x:
            yield from _walk(y)


def parse_hddl_methods(path):
    """Independent parser. Returns (actions, methods); a method is a dict with
    name, head, subs [(label, task)], order {(i, j)}, ordered_kw (bool)."""
    tree = _parse(_tokenize(open(path).read().lower()))
    actions = set()
    methods = []
    for node in _walk(tree):
        if not node or not isinstance(node[0], str):
            continue
        if node[0] == ":action":
            actions.add(node[1])
        if node[0] == ":method":
            kv = {}
            i = 2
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
                items = sb[1:] if sb and sb[0] == "and" else [sb]
                for it in items:
                    if not it:
                        continue
                    if len(it) == 2 and isinstance(it[0], str) and isinstance(it[1], list):
                        subs.append((it[0], it[1][0]))          # (label (task args))
                    else:
                        subs.append((f"_pos{len(subs)}", it[0]))  # (task args)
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
            head = kv.get(":task", [None])[0]
            methods.append(dict(name=node[1], head=head, subs=subs, order=frozenset(order),
                                ordered_kw=ordered_kw))
    return actions, methods


def corpus(po_root=PO_ROOT, dedup="structure"):
    """Yield method records over all nine domains.

    dedup='structure': ORIGINAL rule -- one record per distinct
    (subtask names, primitive flags, explicit order) within a domain.
    dedup='name+structure': additionally keyed by method name.
    dedup='none': every method in every domain file.
    """
    for dom_dir in sorted(glob.glob(f"{po_root}/*/")):
        dom = dom_dir.rstrip("/").split("/")[-1]
        seen = set()
        for f in sorted(glob.glob(f"{dom_dir}*domain.hddl")):
            actions, methods = parse_hddl_methods(f)
            for m in methods:
                names = tuple(t for _, t in m["subs"])
                isprim = tuple(t in actions for t in names)
                sig = (names, isprim, m["order"])
                key = sig if dedup == "structure" else ((m["name"],) + sig if dedup == "name+structure" else None)
                if key is not None:
                    if key in seen:
                        continue
                    seen.add(key)
                yield dict(domain=dom, file=os.path.basename(f), name=m["name"], names=names,
                           isprim=isprim, order=m["order"], ordered_kw=m["ordered_kw"])


def crosscheck_original_parser(po_root=PO_ROOT):
    """Compare the independent parser against the original regex parser."""
    from tcr.experiments.run_po_ipc_overaccept import parse_domain
    n_files = n_match = 0
    diffs = []
    for f in sorted(glob.glob(f"{po_root}/*/*domain.hddl")):
        n_files += 1
        orig = sorted((s, ip, tuple(sorted(o))) for s, ip, o in parse_domain(f))
        actions, ms = parse_hddl_methods(f)
        mine = sorted((tuple(t for _, t in m["subs"]),
                       tuple(t in actions for _, t in m["subs"]), tuple(sorted(m["order"])))
                      for m in ms if len(m["subs"]) >= 2)
        orig_l = sorted((tuple(x.lower() for x in s), ip, o) for s, ip, o in orig)
        if orig_l == mine:
            n_match += 1
        else:
            diffs.append(dict(file=f, n_orig=len(orig_l), n_mine=len(mine)))
    return dict(files=n_files, identical=n_match, diffs=diffs[:10], n_diffs=len(diffs))


# ----------------------------------------------------------------- per unit
def unit_record(m, p, max_enum=8):
    """All per-removal quantities for removing occurrence p from method m."""
    n = len(m["names"])
    E = m["order"]
    O = P.closure(n, E)
    cov = P.covers(n, O)
    gold_lx = P.count_linext(n, O)
    EpE = sorted(P.incident(E, p))               # explicit incident edges (original E_p)
    Hp = sorted(P.incident(cov, p))              # incident covers
    Rexp = P.retained_explicit(n, E, p)
    Rind = P.retained_induced(n, O, p)
    rec = dict(domain=m["domain"], method=m["name"], file=m["file"], p=p, n=n,
               action=m["names"][p], is_prim=bool(m["isprim"][p]), ordered_kw=m["ordered_kw"],
               gold_linext=gold_lx, gold_is_chain=gold_lx == 1,
               n_explicit_incident=len(EpE), n_incident_covers=len(Hp),
               n_incident_closure=len(P.incident(O, p)),
               explicit_has_redundant=len(E) != len(cov),
               lost_nonincident=len(Rind) - len(P.closure(n, Rexp)),
               repeated_labels=len(set(m["names"])) < n)
    # --- original semantics: explicit deletion, explicit incident subsets
    precs, clos = [], {}
    for mask in range(1 << len(EpE)):
        S = [EpE[i] for i in range(len(EpE)) if mask >> i & 1]
        C = set(Rexp) | set(S)
        pr = gold_lx / P.count_linext(n, C)
        precs.append(pr)
        clos[P.closure(n, C)] = pr
    rec["exp_expected_subsets"] = statistics.mean(precs)
    rec["exp_expected_closures"] = statistics.mean(clos.values())
    rec["exp_worst"] = min(precs)
    rec["exp_gap_subsets"] = sum(x < 1 - 1e-12 for x in precs) / len(precs)
    rec["exp_n_subsets"] = len(precs)
    rec["exp_n_closures"] = len(clos)
    # --- induced semantics: gold-edge-only family = subsets of incident closure pairs
    EpO = sorted(P.incident(O, p))
    clos2 = {}
    if len(EpO) <= 14:
        for mask in range(1 << len(EpO)):
            S = [EpO[i] for i in range(len(EpO)) if mask >> i & 1]
            C = P.closure(n, set(Rind) | set(S))
            if C not in clos2:
                clos2[C] = gold_lx / P.count_linext(n, C)
        rec["ind_expected_closures"] = statistics.mean(clos2.values())
        rec["ind_n_closures"] = len(clos2)
        rec["ind_gap_closures"] = sum(x < 1 - 1e-12 for x in clos2.values()) / len(clos2)
    cs = [gold_lx / P.count_linext(n, set(Rind) | {Hp[i] for i in range(len(Hp)) if mask >> i & 1})
          for mask in range(1 << len(Hp))]
    rec["ind_expected_cover_subsets"] = statistics.mean(cs)
    rec["ind_worst"] = gold_lx / P.count_linext(n, Rind)
    # --- slot tie-break: an :ordered-subtasks method stays a total list, so the
    # insertion slot fixes the order; the target fixes the slot (unless the
    # neighbouring labels repeat).  Precision 1 in that case.
    rec["slot_tiebreak_applicable"] = bool(m["ordered_kw"])
    # --- Algorithm 1 / direct restoration under both deletion semantics
    C1, tr1 = P.algorithm1(n, O, p)
    C2, tr2 = P.algorithm1(n, O, p, retained=Rexp)
    rec["alg1_additions_induced"] = len(tr1)
    rec["alg1_additions_explicit"] = len(tr2)
    rec["alg1_equals_direct"] = (P.closure(n, C1) == O and P.closure(n, C2) == O
                                 and {e for _, e in tr1} == set(Hp) == {e for _, e in tr2})
    # --- action-string unit (enumerative)
    if n <= max_enum:
        sm = P.str_metrics(m["names"], Rexp, O)
        rec["exp_worst_str"] = sm["precision"]
        sm2 = P.str_metrics(m["names"], Rind, O)
        rec["ind_worst_str"] = sm2["precision"]
    return rec


def build_units(po_root=PO_ROOT, max_width=14, dedup="structure"):
    units, methods = [], []
    for m in corpus(po_root, dedup):
        n = len(m["names"])
        methods.append(dict(domain=m["domain"], name=m["name"], n=n, ordered_kw=m["ordered_kw"],
                            n_prim=sum(m["isprim"]), n_edges=len(m["order"]),
                            gold_linext=P.count_linext(n, m["order"]) if 1 <= n <= 18 else None))
        if n < 2 or n > max_width:
            continue
        for p in range(n):
            if not P.incident(m["order"], p):
                continue
            units.append(unit_record(m, p))
    return units, methods


# --------------------------------------------------------------- aggregates
def _agg(us, key):
    vals = [u[key] for u in us if u.get(key) is not None]
    if not vals:
        return None
    by_dom, by_meth = defaultdict(list), defaultdict(list)
    for u in us:
        if u.get(key) is None:
            continue
        by_dom[u["domain"]].append(u[key])
        by_meth[(u["domain"], u["method"], u["file"], u["n"])].append(u[key])
    no_pcp = [u[key] for u in us if u["domain"] != "PCP" and u.get(key) is not None]
    return dict(n=len(vals), removal_weighted=statistics.mean(vals),
                method_macro=statistics.mean(statistics.mean(v) for v in by_meth.values()),
                n_method_clusters=len(by_meth),
                domain_macro=statistics.mean(statistics.mean(v) for v in by_dom.values()),
                n_domains=len(by_dom),
                leave_pcp_out=statistics.mean(no_pcp) if no_pcp else None, n_leave_pcp_out=len(no_pcp),
                min=min(vals), max=max(vals))


def _cluster_boot(us, key, cluster, n=2000, seed=0):
    groups = defaultdict(list)
    for u in us:
        if u.get(key) is not None:
            groups[cluster(u)].append(u[key])
    g = list(groups.values())
    if len(g) < 2:
        return None
    rng = random.Random(seed)
    bs = []
    for _ in range(n):
        vals = []
        for _ in range(len(g)):
            vals.extend(g[rng.randrange(len(g))])
        bs.append(statistics.mean(vals))
    bs.sort()
    return [bs[int(0.025 * n)], bs[int(0.975 * n)]]


KEYS = ["exp_expected_subsets", "exp_expected_closures", "exp_worst", "exp_gap_subsets",
        "ind_expected_closures", "ind_expected_cover_subsets", "ind_worst",
        "exp_worst_str", "ind_worst_str",
        "n_explicit_incident", "n_incident_covers", "alg1_additions_induced"]


def summarize(units, methods):
    prim = [u for u in units if u["is_prim"]]
    out = {"counts": {}, "aggregates": {}, "per_domain": {}, "subsets": {}}
    c = out["counts"]
    c["methods_all_records"] = len(methods)
    c["methods_ge2_subtasks"] = sum(m["n"] >= 2 for m in methods)
    c["methods_with_primitive_unit"] = len({(u["domain"], u["method"], u["file"], u["n"], tuple()) for u in prim})
    c["removal_units_primitive"] = len(prim)
    c["removal_units_any_subtask"] = len(units)
    c["units_per_domain"] = {d: sum(u["domain"] == d for u in prim) for d in sorted({u["domain"] for u in prim})}
    c["pcp_share"] = c["units_per_domain"].get("PCP", 0) / max(1, len(prim))
    c["primitive_units_gold_partial"] = sum(not u["gold_is_chain"] for u in prim)
    c["any_subtask_units_gold_partial"] = sum(not u["gold_is_chain"] for u in units)
    gp_methods = {(u["domain"], u["method"], u["file"], u["n"]) for u in units if not u["gold_is_chain"]}
    c["distinct_methods_gold_partial_with_units"] = len(gp_methods)
    c["distinct_methods_gold_partial_all"] = sum(1 for m in methods if m["gold_linext"] and m["gold_linext"] > 1)
    c["distinct_methods_gold_partial_ordered_somewhere"] = sum(
        1 for m in methods if m["gold_linext"] and m["gold_linext"] > 1 and m["n_edges"] > 0)
    c["primitive_units_from_ordered_subtasks_keyword"] = sum(u["ordered_kw"] for u in prim)
    c["primitive_units_repeated_labels"] = sum(u["repeated_labels"] for u in prim)
    c["primitive_units_explicit_lost_nonincident"] = sum(u["lost_nonincident"] > 0 for u in prim)
    c["primitive_units_explicit_redundant_edges"] = sum(u["explicit_has_redundant"] for u in prim)
    c["alg1_equals_direct_all"] = all(u["alg1_equals_direct"] for u in units)
    c["explicit_incident_eq_covers_all_prim"] = all(u["n_explicit_incident"] == u["n_incident_covers"] for u in prim)
    for k in KEYS:
        out["aggregates"][k] = _agg(prim, k)
    for k in ("exp_expected_subsets", "exp_worst", "ind_worst", "ind_expected_closures"):
        out["aggregates"][k]["ci95_iid_units_ORIGINAL_METHOD"] = _cluster_boot(prim, k, lambda u: id(u))
        out["aggregates"][k]["ci95_method_cluster"] = _cluster_boot(
            prim, k, lambda u: (u["domain"], u["method"], u["file"], u["n"]))
    for d in sorted({u["domain"] for u in prim}):
        us = [u for u in prim if u["domain"] == d]
        out["per_domain"][d] = {k: (statistics.mean(u[k] for u in us if u.get(k) is not None)
                                    if any(u.get(k) is not None for u in us) else None) for k in KEYS}
        out["per_domain"][d]["n"] = len(us)
        out["per_domain"][d]["n_methods"] = len({(u["method"], u["file"], u["n"]) for u in us})
        out["per_domain"][d]["n_ordered_kw"] = sum(u["ordered_kw"] for u in us)
    subsets = {
        "chain_gold_primitive": [u for u in prim if u["gold_is_chain"]],
        "nonchain_gold_primitive": [u for u in prim if not u["gold_is_chain"]],
        "nonchain_gold_any_subtask_ORIGINAL_n24": [u for u in units if not u["gold_is_chain"]],
        "ordered_subtasks_keyword_primitive": [u for u in prim if u["ordered_kw"]],
        "explicit_ordering_block_primitive": [u for u in prim if not u["ordered_kw"]],
    }
    for name, us in subsets.items():
        out["subsets"][name] = {"n": len(us), "domains": sorted({u["domain"] for u in us}),
                                **{k: (_agg(us, k) or {}).get("removal_weighted") for k in KEYS}}
    # "98.8% affected": over ALL primitive subtasks incl. those with no incident edge
    return out


def affected_census(po_root=PO_ROOT, max_width=18):
    """Reproduce 'mean local precision 0.235 over 784 subtasks, 98.8% affected'."""
    tot = aff = 0
    precs = []
    methods_all = methods_some_unaffected = methods_with_prim = 0
    for m in corpus(po_root):
        n = len(m["names"])
        if n < 2 or n > max_width:
            continue
        g = P.count_linext(n, m["order"])
        flags = []
        for p in range(n):
            if not m["isprim"][p]:
                continue
            r = P.count_linext(n, P.retained_explicit(n, m["order"], p))
            precs.append(g / r)
            flags.append(g / r < 0.9999)
        if flags:
            methods_with_prim += 1
            methods_some_unaffected += not all(flags)
            tot += len(flags)
            aff += sum(flags)
    return dict(n_primitive_subtasks=tot, n_affected=aff, frac_affected=aff / tot,
                mean_local_precision=statistics.mean(precs), n_unaffected=tot - aff,
                methods_with_primitive_subtask=methods_with_prim,
                methods_with_some_unaffected_primitive=methods_some_unaffected)


def run(out_dir="results"):
    os.makedirs(out_dir, exist_ok=True)
    units, methods = build_units()
    with open(f"{out_dir}/po_units.jsonl", "w") as f:
        for u in units:
            f.write(json.dumps(u) + "\n")
    rep = summarize(units, methods)
    rep["parser_crosscheck"] = crosscheck_original_parser()
    rep["affected_census"] = affected_census()
    rep["dedup_sensitivity"] = {}
    for dd in ("name+structure", "none"):
        u2, m2 = build_units(dedup=dd)
        pr = [u for u in u2 if u["is_prim"]]
        rep["dedup_sensitivity"][dd] = dict(
            methods=len(m2), primitive_units=len(pr),
            exp_expected_subsets=statistics.mean(u["exp_expected_subsets"] for u in pr),
            exp_worst=statistics.mean(u["exp_worst"] for u in pr),
            ind_worst=statistics.mean(u["ind_worst"] for u in pr))
    json.dump(rep, open(f"{out_dir}/po_corpus_summary.json", "w"), indent=1, default=str)
    return rep


if __name__ == "__main__":
    r = run()
    print(json.dumps({k: r[k] for k in ("counts", "parser_crosscheck", "affected_census", "dedup_sensitivity")}, indent=1, default=str))
    for k, v in r["aggregates"].items():
        print(k, json.dumps(v, default=str))
    print(json.dumps(r["subsets"], indent=1, default=str))
