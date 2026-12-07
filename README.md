# Precision-aware repair of HTN domains

Code, results and figure scripts for the paper *Minimum-Cost HTN Domain Repair Is
Precision-Blind: Measuring the Gap and Narrowing It with a Few Labeled Plans* (under
double-blind review).

Automated repair of a flawed hierarchical task network (HTN) domain inserts missing actions
into method bodies until a target plan is derivable again, at minimum edit cost. That objective
constrains one plan. This repository measures how much gold-invalid behavior equal-cost repairs
accept (precision). It enumerates the full minimum-cost repair set exactly with answer-set
programming (ASP), audits published LLM repairs against it, and solves **minimum-cost consistent
repair**: the cheapest repair that also accepts plans labeled valid and rejects plans labeled
invalid.

## Method

![Method overview](figures/fig_overview.png)

1. **Grammar view.** A totally ordered (TO) HTN domain is a context-free grammar: compound tasks
   are non-terminals, actions are terminals, methods are productions, and plan verification is
   membership. `src/tcr/cfg/membership.py` is an Earley recognizer, differentially tested
   against a brute-force oracle.
2. **Target pruning.** Methods that cannot take part in deriving the target plan π\* are removed
   (`src/tcr/repair/prune.py`).
3. **Minimum-cost set M\*.** ASP (clingo) finds the minimum number of action insertions c\* that
   make π\* derivable and enumerates every repair at that cost (`experiments/asp_repair.py`).
4. **Precision audit.** Cached LLM repairs and the members of M\* are scored by how much of what
   they accept is gold-valid (`experiments/to_audit.py`, `experiments/to_selector*.py`).
5. **Validity queries.** A few yes/no gold answers on strings that split M\* select within it,
   or force a re-solve when no member is consistent (`experiments/selection_bound.py`,
   `experiments/multiplan_repair.py`).
6. **Consistent repair.** Re-solve with labeled plans as hard constraints (accept the valid ones,
   reject the invalid ones), using insertions plus a method switch-off edit, by multi-shot ASP
   with a counterexample loop (`experiments/cegis_repair.py`). Deciding it is NP-complete, and it
   is always feasible when the labels come from the target-pruned gold domain.
7. **Partial-order (PO) methods.** For PO methods the repair must also restore orderings. A
   version-space learner identifies the gold order from validity queries, with a Bayesian update
   under label noise (`experiments/po_learner.py`, `experiments/po_noisy.py`).

The formal results (undecidability of precision for recursive domains, the NP-completeness
reduction, and the feasibility statement) are checked by enumeration on small instances in
`experiments/exp_formal.py`, `experiments/formal.py` and `tests/experiments/`.

## Datasets

All inputs are public; see [data/README.md](data/README.md) for download commands and the exact
versions.

* **TO repair benchmark.** The missing-action benchmark over the totally ordered IPC 2020 domains:
  grounded domains with actions removed from method bodies (several removals per instance), one
  target plan per instance, and the removals as ground truth. 156 instances are non-trivial
  (the target is no longer derivable). Grounded sizes reach 1.3M methods before pruning.
* **Cached LLM repairs.** The published outputs of two LLM repair pipelines on that benchmark
  (`o4-mini-high`, `gpt-oss-120b-high`), taken from the pipeline's public artifact.
* **IPC 2020 PO domains.** The nine partial-order domains of the IPC 2020 HTN track, giving 775
  removal cases.
* **Non-chain PO benchmark.** Methods with non-chain gold orders, built from the IPC 2020 and
  IPC 2023 PO tracks plus synthetic posets (`experiments/po_nonchain.py`).
* **Synthetic families.** Small domains with a known conformance gap and a gap-free control
  (`src/tcr/data/synthetic.py`).

## Evaluation settings

| Quantity | Definition |
|---|---|
| `gw_L` (generator-weighted validity) | share of plans drawn from the repaired domain's generator at the target length L that the gold domain accepts; 200 draws per repair, seed 9001 |
| `gw_window` | the same over lengths L−2 … L+2 (catches off-length leaks) |
| exact precision | share of distinct strings of length L accepted by the repair that are gold-valid, where the language slice is enumerable |
| recall | share of held-out gold plans in the window that the repair accepts (seed 9002; never the target or an example plan) |
| insertion precision | share of inserted actions that restore a ground-truth removal in the same method |
| uniform over M\* | a cost-only repairer is indifferent among equal-cost repairs, so it is scored as the expectation over M\* (with the best member as an oracle ceiling), never as one tie-break |

* **Labels.** Example plans are distinct valid plans from the gold generator at lengths L±2
  (teacher seed 5001), standing in for plans a modeler supplies; validity queries use seed 5004.
  Label-source variants (nearest, farthest, or longer plans, and one wrong label) use seeds
  5101–5103.
* **Cohort.** The consistent-repair results are reported on the 95 instances whose gold window
  holds at least two valid plans besides π\* and where every arm was solved; results on all
  instances are in the same summary file.
* **Statistics.** 95% intervals come from a problem-cluster bootstrap (several plans share one
  problem), with 4,000 replicates. Differences are paired against M\* on the same instance and the
  same held-out plans.
* **Limits.** 1,200 s per ASP solve, 900 s per enumeration of an optimal set (at most 300 members
  kept, at most 60 evaluated), 4 h per instance for consistent repair. Search uses clasp's
  core-guided optimization (`--opt-strategy=usc`).
* **LLM baseline.** Claude Haiku 5.5 (`claude-haiku-5-5`) gets the pipeline's published prompt
  verbatim, with and without the two example plans. Three samples are drawn per instance and
  condition, with default adaptive reasoning, at most 32,000 output tokens and no sampling
  parameters, through the batch API. Responses are decoded and verified locally: a response must
  be a legal insertion-only repair that derives π\* (and both example plans in the second
  condition).
* **Hardware.** One machine with two Intel Xeon Gold 5215 CPUs (40 cores) and 754 GB RAM, Ubuntu 22.04 LTS (Linux 5.15); Python
  3.10.12, clingo 5.8.0, NumPy 2.2.6. No GPU is used. The machine was shared, so timeouts depend
  on load.

## Main results

| Finding | Result file |
|---|---|
| Published LLM repairs have median `gw_L` 0.16 at the target length | `results/to_audit_summary.json` |
| In 35 of 90 complete M\*, every member admits a gold-invalid plan, so no tie-break is precise at L | `results/to_selector_summary.json` |
| Across 124 M\*, four validity queries raise `gw_L` from 0.414 to 0.562 (best member 0.624) | `results/to_selector_summary.json`, `results/to_selector_bound.jsonl` |
| Two example plans raise `gw_L` from 0.365 to 0.590 and recall from 0.395 to 0.799 (95 instances) | `results/multiplan_repair_summary.json` |
| Two plans plus four queries reach 0.676, above the best member of M\* (0.561) | `results/multiplan_repair_summary.json` |
| Labels move insertions to the true removals (insertion precision 0.306 to 0.509) | `results/location_accuracy.jsonl` |
| Plans far from the target help more than near ones; a wrong label sometimes shows up as infeasibility and otherwise lowers validity | `results/label_source.jsonl` |
| Given the same two plans, Claude Haiku 5.5 matches exact consistent repair where it succeeds (87 of 95 instances), and exact repair also certifies minimality | `results/llm_multiplan.jsonl` |
| PO: ordering the reinserted action as in the target is exact in 99.7% of 775 IPC 2020 cases; on non-chain orders a version-space learner needs 5.7 queries on average | `results/po_corpus_summary.json`, `results/po_nonchain_summary.json` |

`python -m experiments.agg_multiplan` and the other `agg_*` modules print these summaries from
the per-instance records.

## Repository layout

```
src/tcr/            library (standard library only): types, Earley membership + brute-force oracle,
                    PANDA .sas adapter, masking/decoding of LLM repairs, target pruning, synthetic families
experiments/        one module per experiment; asp_repair.py and cegis_repair.py hold the ASP encodings
tests/core/         library tests (membership against the oracle, pipeline invariants)
tests/experiments/  ASP encodings against brute force, formal checks, reductions, PO learner
results/            per-instance records (*.jsonl) and summaries (*_summary.json) behind every number
figures/            figures (PDF + PNG) and their scripts in figures/src/
reproduce.py        single entry point
```

## Reproduce

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[experiments,figures,dev]"     # clingo 5.8.0, numpy, matplotlib, pytest

python reproduce.py list          # stages in run order and what each needs
python reproduce.py fast          # tests + exact fixtures: minutes, no download
python reproduce.py figures       # rebuild figures/ from the shipped results/
# after downloading the data (data/README.md):
python reproduce.py full -j 16    # every experiment
python reproduce.py stage multiplan_repair -j 16   # one stage
```

* **Resuming.** Expensive stages write one JSON record per instance and skip instances already
  present, so a stopped run resumes. Delete a stage's files in `results/` to rerun it.
* **Run time.** The full run takes days on one 40-core machine; the TO audit, the selector pools
  and consistent repair dominate. Memory stays below 2 GB per worker except while parsing the
  largest grounded instances.
* **Determinism.** Everything in `fast`, minimum costs, complete optimal sets and exact precision
  is deterministic. Sampled quantities use the fixed seeds above, and `reproduce.py` sets
  `PYTHONHASHSEED=0`. ASP enumeration order can differ between clingo versions; sets are sorted
  before use, but a capped set (flagged in the records) can hold a different subset.
* **LLM baseline (optional, paid API).** `ANTHROPIC_API_KEY=... python reproduce.py stage
  llm_baseline` submits 570 requests through the batch API, then decodes and evaluates the
  responses offline. Sampled model output is not bit-reproducible; the evaluated records of our
  run are in `results/llm_multiplan.jsonl`.
* **Large outputs.** `results/po_learner_runs.jsonl` and `results/po_nonchain_runs.jsonl`
  (300 MB and 190 MB) ship gzipped; `reproduce.py` unpacks them on first use.

## License

MIT (see [LICENSE](LICENSE)).
