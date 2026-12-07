"""Record the exhaustive checks of the PO restoration statement (counts and failures)."""
import json
import sys
import time

from .formal import prop2_counterexample, verify_theorem


def run(out="results/formal_checks.json", full=False):
    cfgs = [(2, "all", "induced"), (3, "all", "induced"), (3, "all", "explicit"),
            (4, "incident", "induced"), (4, "incident", "explicit")]
    if full:
        cfgs += [(4, "all", "induced"), (4, "all", "explicit"), (5, "incident", "induced")]
    res = dict(theorem_A=[], prop2_counterexample=prop2_counterexample())
    for n, u, r in cfgs:
        t0 = time.time()
        st = verify_theorem(n, u, r)
        st["seconds"] = round(time.time() - t0, 1)
        res["theorem_A"].append(st)
        json.dump(res, open(out, "w"), indent=1, default=str)
        print(n, u, r, {k: st[k] for k in ("posets", "cases", "addition_sets", "acyclic_sets", "both_hold",
                                           "precision_only_cheaper", "isolated_p", "n_failures", "seconds")}, flush=True)
    return res


if __name__ == "__main__":
    run(full="full" in sys.argv)
