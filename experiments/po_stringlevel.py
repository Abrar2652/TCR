"""String-level validator for the PO learner (closes "no string-level PO validator").

po_learner labels LABELED-OCCURRENCE extensions.  A validator that sees only the
action string cannot tell two occurrences of the same action apart.  Here the
learner submits action strings and the validator answers whether the string is
a linearization of the gold order under SOME assignment of equal-labeled
occurrences.  Hypotheses are the (D, U) space of po_learner (induced deletion);
hypotheses with the same string language are one class and cannot be separated.

Population: every IPC-2020 primitive removal unit (the 775 of the census) with
n <= MAX_N occurrences; units with repeated action labels are reported apart.
"""
from __future__ import annotations

import json
import random
import statistics

from . import posets as P
from .po_corpus import corpus
from .po_learner import _random_extension, hypotheses, to_order
from .selection_bound import greedy_halving

MAX_N = 8


def unit(m, p, seed=0):
    n = len(m["names"])
    labels = m["names"]
    O = P.closure(n, m["order"])
    R = P.retained_induced(n, O, p)
    target = _random_extension(n, O, random.Random(1000 * seed + p))
    hyps, trunc = hypotheses(n, R, p, target, "induced")
    gold_ext = set(P.linexts(n, O))
    gold_str = P.action_strings(labels, gold_ext)
    langs, ext_sets = [], []
    for h in hyps:
        ex = set(P.linexts(n, to_order(n, R, p, h)))
        ext_sets.append(frozenset(ex))
        langs.append(P.action_strings(labels, ex))
    out = dict(domain=m["domain"], method=m["name"], n=n, p=p, repeated_labels=len(set(labels)) < n,
               n_hyp=len(hyps), n_ext_classes=len(set(ext_sets)), n_string_classes=len(set(langs)))
    for level, sets, gold in (("string", langs, gold_str), ("extension", ext_sets, frozenset(gold_ext))):
        cls = sorted(set(sets), key=lambda s: sorted(s))
        Q = sorted(set().union(*cls))
        mat = [tuple(q in c for q in Q) for c in cls]
        y = tuple(q in gold for q in Q)
        alive, asked, status = greedy_halving(mat, y)
        ok = status == "separated" and len(alive) == 1 and cls[alive[0]] == gold
        out[level] = dict(k=len(cls), queries=asked, status=status, identified_gold_language=ok,
                          hypotheses_in_gold_class=sum(s == gold for s in sets))
    return out


def run(out_dir="results"):
    recs, skipped = [], 0
    for m in corpus():
        n = len(m["names"])
        if n < 2:
            continue
        for p in range(n):
            if not m["isprim"][p] or not P.incident(m["order"], p):
                continue
            if n > MAX_N:
                skipped += 1
                continue
            recs.append(unit(m, p))

    def summ(v):
        return dict(n=len(v),
                    string_identified=sum(r["string"]["identified_gold_language"] for r in v),
                    string_queries_mean=statistics.mean(r["string"]["queries"] for r in v) if v else None,
                    string_queries_max=max((r["string"]["queries"] for r in v), default=None),
                    extension_queries_mean=statistics.mean(r["extension"]["queries"] for r in v) if v else None,
                    units_where_string_classes_fewer=sum(r["n_string_classes"] < r["n_ext_classes"] for r in v),
                    units_gold_class_has_several_orders=sum(r["string"]["hypotheses_in_gold_class"] > 1 for r in v),
                    mean_classes_string=statistics.mean(r["n_string_classes"] for r in v) if v else None,
                    mean_classes_extension=statistics.mean(r["n_ext_classes"] for r in v) if v else None)
    out = dict(max_n=MAX_N, skipped_n_gt_max=skipped, all=summ(recs),
               repeated_labels=summ([r for r in recs if r["repeated_labels"]]),
               distinct_labels=summ([r for r in recs if not r["repeated_labels"]]))
    json.dump(out, open(f"{out_dir}/po_stringlevel.json", "w"), indent=1)
    with open(f"{out_dir}/po_stringlevel_units.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    return out


if __name__ == "__main__":
    print(json.dumps(run(), indent=1))
