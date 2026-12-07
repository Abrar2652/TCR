"""Summarize cost layers above the certified minimum (to_frontier.jsonl)."""
import json
import os
import statistics
from collections import Counter

from .to_frontier import LAYER


def run(out_dir="results"):
    p = f"{out_dir}/to_frontier.jsonl"
    if not os.path.exists(p):
        return None
    recs = [json.loads(l) for l in open(p)]
    ok = [r for r in recs if r["stage"] == "ok"]

    def cert(l):
        return l["complete"] and not l["sampled"] and l["all_exact"]

    imprecise = [r for r in ok if (r["layers"][0]["max_precision"] or 0) < 1.0]
    first = Counter()
    for r in imprecise:
        hit = next((l["cost"] - r["min_cost"] for l in r["layers"] if l["max_precision"] is not None and l["max_precision"] >= 1.0), None)
        if hit is not None:
            first[f"precise repair found at min+{hit}"] += 1
        elif all(cert(l) for l in r["layers"]):
            first["certified: no precise repair up to min+2"] += 1
        else:
            first["none found; a layer is capped or sampled (not certified)"] += 1
    gap = [r["gold_restoration_cost_on_pruned_scope"] - r["min_cost"] for r in imprecise]
    gain = [max(l["max_precision"] for l in r["layers"] if l["max_precision"] is not None) - r["layers"][0]["max_precision"] for r in imprecise]
    out = dict(config=str(LAYER), n_instances=len(recs), stages=str(dict(Counter(r["stage"] for r in recs))), n_ok=len(ok),
               n_all_three_layers_certified=sum(all(cert(l) for l in r["layers"]) for r in ok),
               n_min_layer_certified=sum(cert(r["layers"][0]) for r in ok),
               n_min_layer_contains_precise_repair=len(ok) - len(imprecise),
               n_min_layer_without_precise_repair=len(imprecise),
               **{f"imprecise at minimum: {k}": v for k, v in sorted(first.items())},
               imprecise_gold_restoration_minus_min_cost_median=statistics.median(gap) if gap else None,
               imprecise_gold_restoration_minus_min_cost_max=max(gap) if gap else None,
               imprecise_mean_gain_in_best_precision_within_two_layers=statistics.mean(gain) if gain else None,
               layer_sizes_median=str([statistics.median(r["layers"][i]["n_repairs"] for r in ok) for i in range(3)]) if ok else None,
               layers_complete=str([sum(r["layers"][i]["complete"] for r in ok) for i in range(3)]) if ok else None)
    json.dump(out, open(f"{out_dir}/to_frontier_summary.json", "w"), indent=1)
    return out


if __name__ == "__main__":
    print(json.dumps(run(), indent=1))
