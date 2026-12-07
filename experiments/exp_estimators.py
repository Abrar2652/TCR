"""What each TO statistic estimates, on exactly solvable fixtures.

For every fixture: exact generator-weighted validity, exact uniform distinct-
string precision, exact escaping-edges precision, and the behaviour of (i) the
ORIGINAL statistic and (ii) the iid generator-weighted estimator across seeds
and budgets 100 / 800."""
from __future__ import annotations

import json
import os
import random
import statistics

from tcr.cfg.membership import accepts
from tcr.core.types import Domain, Method

from .to_exact import (PCFG, escaping_edges_precision, exact_distinct_precision,
                       exact_generator_validity, language_upto, original_statistic,
                       sampled_generator_validity, zero_error_upper)


def D(prims, rules, start="S"):
    comps = {h for h, _ in rules}
    return Domain(frozenset(prims), frozenset(comps),
                  tuple(Method(f"m{i}", h, tuple(b)) for i, (h, b) in enumerate(rules)), start)


def fixtures():
    out = {}
    gold2 = D("ab" + "c", [("S", ["Main"]), ("S", ["Alt"]), ("Main", ["a", "G", "b"]),
                            ("Alt", ["b", "G", "a"]), ("G", ["c"])])
    bad2 = D("abc", [("S", ["Main"]), ("S", ["Alt"]), ("Main", ["a", "c", "G", "b"]),
                     ("Alt", ["b", "G", "a"]), ("G", [])])
    out["fig2_main_only"] = dict(rep=bad2, gold=gold2, L=3, note="leak gadget, target-local repair (c = crit)")
    out["fig2_shared"] = dict(rep=gold2, gold=gold2, L=3, note="leak gadget, shared repair")
    lin = D("abc", [("S", ["a", "X"]), ("X", ["b", "c"])])
    out["linear_control"] = dict(rep=lin, gold=lin, L=3, note="ambiguity-free control")
    g99 = D("uvw", [("S", ["u", "v"])])
    r99 = D("uvw", [("S", ["u", "v"])] * 99 + [("S", ["v", "u"])])
    out["99valid_1invalid"] = dict(rep=r99, gold=g99, L=2,
                                   note="valid string has 99 derivations, invalid string 1")
    r1 = D("uvw", [("S", ["u", "v"])] + [("S", ["v", "u"])] * 99)
    out["1valid_99invalid"] = dict(rep=r1, gold=g99, L=2,
                                   note="valid string has 1 derivation, invalid string 99")
    gr = D("abc", [("S", ["a", "S"]), ("S", ["c"])])
    rr = D("abc", [("S", ["a", "S"]), ("S", ["b", "S"]), ("S", ["c"])])
    rs = D("abc", [("S", ["a", "S"]), ("S", ["a", "S"]), ("S", ["b", "S"]), ("S", ["c"])])
    for L in (4, 8, 12):
        out[f"recursive_uniform_L{L}"] = dict(rep=rr, gold=gr, L=L, note="S->aS|bS|c vs gold S->aS|c")
        out[f"recursive_skewed_L{L}"] = dict(rep=rs, gold=gr, L=L,
                                             note="as above but the valid branch has 2 derivations")
    return out


def run(out_path="results/estimator_fixtures.json", n_seeds=20):
    res = {}
    for name, fx in fixtures().items():
        rep, gold, L = fx["rep"], fx["gold"], fx["L"]
        lang_rep = language_upto(rep, L)
        lang_gold = language_upto(gold, L)
        exact = dict(
            generator_weighted_validity=exact_generator_validity(rep, gold, L),
            uniform_distinct=exact_distinct_precision(rep, gold, L),
            escaping_edges_scope_len_le_L=escaping_edges_precision(lang_rep, sorted(lang_gold)),
            escaping_edges_scope_len_eq_L=escaping_edges_precision(
                {w for w in lang_rep if len(w) == L}, sorted(w for w in lang_gold if len(w) == L)),
            length_prob=PCFG(rep, L).length_prob(L),
            full_scope_distinct_precision=len(lang_rep & lang_gold) / len(lang_rep),
            full_scope_distinct_recall=len(lang_rep & lang_gold) / len(lang_gold),
        )
        row = dict(note=fx["note"], L=L, exact=exact, budgets={})
        gw, ud = exact["generator_weighted_validity"], exact["uniform_distinct"]["precision"]
        pc = PCFG(rep, L)
        for n in (100, 800):
            orig = [original_statistic(rep, gold, L, seed=s, n=n) for s in range(n_seeds)]
            iid = [sampled_generator_validity(rep, gold, L, n, seed=s, pcfg=pc) for s in range(n_seeds)]
            ov = [o["estimate"] for o in orig if o["estimate"] is not None]
            iv = [i["estimate"] for i in iid]
            cover = sum(i["ci95"][0] - 1e-12 <= gw <= i["ci95"][1] + 1e-12 for i in iid) / len(iid)
            row["budgets"][n] = dict(
                original_mean=statistics.mean(ov) if ov else None,
                original_sd=statistics.pstdev(ov) if ov else None,
                original_mean_distinct_found=statistics.mean(o["n_distinct"] for o in orig),
                original_bias_vs_generator_weighted=(statistics.mean(ov) - gw) if ov else None,
                original_bias_vs_uniform_distinct=(statistics.mean(ov) - ud) if ov else None,
                iid_mean=statistics.mean(iv), iid_sd=statistics.pstdev(iv),
                iid_bias_vs_generator_weighted=statistics.mean(iv) - gw,
                iid_wilson_coverage_of_exact=cover,
                iid_mean_dup_rate=statistics.mean(i["dup_rate"] for i in iid),
                zero_error_95_upper_bound_if_no_errors=zero_error_upper(n),
            )
        res[name] = row
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(res, open(out_path, "w"), indent=1)
    return res


if __name__ == "__main__":
    r = run()
    for k, v in r.items():
        e = v["exact"]
        print(f"{k:24s} L={v['L']:2d} GW={e['generator_weighted_validity']:.4f} UD={e['uniform_distinct']['precision']:.4f} "
              f"etcP<=L={e['escaping_edges_scope_len_le_L']['precision']:.3f} | "
              + " | ".join(f"n={n}: orig={b['original_mean']:.4f} (k={b['original_mean_distinct_found']:.0f}) iid={b['iid_mean']:.4f} cov={b['iid_wilson_coverage_of_exact']:.2f}"
                           for n, b in v["budgets"].items()))
