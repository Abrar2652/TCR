#!/usr/bin/env python3
"""Single entry point for every experiment, aggregate and figure.

    python reproduce.py fast            # tests + exact fixtures (minutes, no download)
    python reproduce.py full [-j N]     # every experiment (days on one machine; needs data/, see data/README.md)
    python reproduce.py stage NAME      # one stage (names below)
    python reproduce.py figures         # rebuild figures/ from results/
    python reproduce.py list            # stages in run order

Outputs go to results/.  Expensive stages write one JSON record per instance and skip
instances already present, so an interrupted run resumes; delete a stage's files in
results/ to rerun it from scratch.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
ENV = dict(os.environ, PYTHONPATH=REPO + os.pathsep + os.path.join(REPO, "src") + os.pathsep
           + os.environ.get("PYTHONPATH", ""), PYTHONHASHSEED="0")

# name -> (list of module invocations, needs)
STAGES = {
    "tests":              ([["pytest", "-q", "tests"]], "-"),
    "corollary":          ([["experiments.exp_corollary"]], "-"),
    "estimators":         ([["experiments.exp_estimators"]], "-"),
    "formal":             ([["experiments.exp_formal", "full"]], "-"),
    "po_corpus":          ([["experiments.po_corpus"]], "IPC 2020 PO domains"),
    "po_interact":        ([["experiments.po_interact"]], "IPC 2020 PO domains"),
    "po_stringlevel":     ([["experiments.po_stringlevel"]], "IPC 2020 PO domains"),
    "po_learner":         ([["experiments.exp_po_learner"]], "IPC 2020 PO domains"),
    "po_nonchain":        ([["experiments.po_nonchain", "run", "{j}"], ["experiments.agg_po_nonchain"]],
                           "IPC 2020 + 2023 PO domains"),
    "to_audit":           ([["experiments.to_audit", "openai-o4-mini-high", "{j}"],
                            ["experiments.to_audit", "openai-gpt-oss-120b-high", "{j}"]],
                           "TO benchmark + cached LLM repairs"),
    "to_audit_longlimit": ([["experiments.to_audit_longlimit", "openai-o4-mini-high", "{j}"],
                            ["experiments.to_audit_longlimit", "merge", "openai-o4-mini-high"],
                            ["experiments.to_audit_longlimit", "openai-gpt-oss-120b-high", "{j}"],
                            ["experiments.to_audit_longlimit", "merge", "openai-gpt-oss-120b-high"]],
                           "to_audit output"),
    "to_broad":           ([["experiments.to_broad", "{j}"]], "to_audit output"),
    "to_selector_synthetic": ([["experiments.to_selector", "synthetic"]], "-"),
    "to_selector_ipc":    ([["experiments.to_selector", "ipc", "{j}"], ["experiments.to_selector_large", "{j}"],
                            ["experiments.to_selector_coreguided", "{j}", "2", "7200"]], "TO benchmark"),
    "to_selector_bound":  ([["experiments.to_selector_bound", "{j}"]], "to_selector_ipc output"),
    "to_selector_exec":   ([["experiments.to_selector_exec", "{j}"], ["experiments.agg_selector_exec"]],
                           "to_selector_ipc output"),
    "imprecision_sources": ([["experiments.imprecision_sources", "{j}"]], "TO benchmark"),
    "to_frontier":        ([["experiments.to_frontier", "{j}"], ["experiments.agg_frontier"]],
                           "to_selector_ipc output"),
    "multiplan_repair":   ([["experiments.multiplan_repair", "{j}"], ["experiments.sibling_alphabet", "{j}"],
                            ["experiments.location_accuracy", "{j}"], ["experiments.select_vs_resolve", "{j}"],
                            ["experiments.label_source", "{j}"], ["experiments.agg_multiplan"]],
                           "to_selector_exec + to_frontier output"),
    "demo_seeds":         ([["experiments.demo_seeds", "{j}"], ["experiments.demo_seeds", "agg"],
                            ["experiments.verify_lists"]],
                           "multiplan_repair output"),
    "certify":            ([["experiments.certify", "{j}"], ["experiments.certify", "agg"]],
                           "multiplan_repair output"),
    "aggregate":          ([["experiments.agg_to"], ["experiments.agg_selector"], ["experiments.agg_po_nonchain"],
                            ["experiments.agg_multiplan"]], "stage outputs"),
}
FAST = ["tests", "corollary", "estimators"]
FULL = FAST + ["po_corpus", "po_interact", "po_stringlevel", "formal", "po_learner", "po_nonchain", "to_audit", "to_audit_longlimit", "to_broad",
               "to_selector_synthetic", "to_selector_ipc", "to_selector_bound", "to_selector_exec",
               "imprecision_sources", "to_frontier", "multiplan_repair", "demo_seeds", "certify", "aggregate"]
# Not part of `full`: the LLM baseline queries a paid API (needs ANTHROPIC_API_KEY); its
# responses are evaluated offline and the evaluated records ship in results/.
STAGES["llm_baseline"] = ([["experiments.llm_multiplan", "submit"], ["experiments.llm_multiplan", "collect", "{j}"],
                           ["experiments.agg_multiplan"]], "ANTHROPIC_API_KEY; multiplan_repair output")


def unpack():
    """Large per-run records ship gzipped; unpack them once so every module reads plain JSONL."""
    import glob
    import gzip
    import shutil
    for gz in glob.glob(os.path.join(REPO, "results", "*.jsonl.gz")):
        if not os.path.exists(gz[:-3]):
            with gzip.open(gz, "rb") as fi, open(gz[:-3], "wb") as fo:
                shutil.copyfileobj(fi, fo)


def sh(args):
    print("+", " ".join(args), flush=True)
    t0 = time.time()
    r = subprocess.run(args, cwd=REPO, env=ENV)
    print(f"  [{time.time() - t0:.0f}s] exit {r.returncode}", flush=True)
    return r.returncode


def stage(name, jobs):
    if name not in STAGES:
        raise SystemExit(f"unknown stage {name}; see `python reproduce.py list`")
    rc = 0
    for call in STAGES[name][0]:
        call = [a.replace("{j}", str(jobs)) for a in call]
        rc |= sh([PY, "-m", *call])
    return rc


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["fast", "full", "stage", "figures", "list"])
    ap.add_argument("name", nargs="?")
    ap.add_argument("-j", type=int, default=8, help="worker processes (default 8)")
    a = ap.parse_args()
    unpack()
    if a.mode == "list":
        for s in FULL + ["llm_baseline"]:
            print(f"{s:24s} needs: {STAGES[s][1]}")
    elif a.mode == "figures":
        sys.exit(sh([PY, os.path.join("figures", "src", "make_all.py")]))
    elif a.mode == "stage":
        sys.exit(stage(a.name, a.j))
    else:
        rc = 0
        for s in (FAST if a.mode == "fast" else FULL):
            rc |= stage(s, a.j)
        sys.exit(rc)
