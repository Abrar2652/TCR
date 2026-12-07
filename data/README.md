# Data

Nothing in this directory is distributed with the repository; all inputs are public.
Place them as below (paths are relative to the repository root).

| Path | Content | Source |
|---|---|---|
| `data/zenodo_lutalo/socs2024-evaluation/` | Missing-action repair benchmark over the totally ordered IPC 2020 domains (grounded PANDA `.sas` instances, target plans, ground-truth removals) | Zenodo record 10946945, file `socs2024-evaluation.zip` |
| `data/zenodo_lutalo/zenodo/` | Artifact of the CFG-based LLM repair pipeline: cached repairs of `o4-mini-high` and `gpt-oss-120b-high`, prompts, per-instance run folders | Zenodo, DOI 10.5281/zenodo.17620754 |
| `data/ipc2020-domains/` | IPC 2020 HTN domains (partial-order track used for the PO experiments) | `git clone https://github.com/panda-planner-dev/ipc2020-domains`, commit `9e31324` |
| `data/ipc2023-domains/` | IPC 2023 HTN domains (partial-order track; non-chain PO benchmark only) | `git clone https://github.com/ipc2023-htn/ipc2023-domains`, commit `46a5665` |

```bash
mkdir -p data/zenodo_lutalo && cd data/zenodo_lutalo
curl -L -o socs2024-evaluation.zip "https://zenodo.org/records/10946945/files/socs2024-evaluation.zip?download=1"
unzip -q socs2024-evaluation.zip           # -> socs2024-evaluation/
# download the archive of DOI 10.5281/zenodo.17620754 and unpack it here as zenodo/
cd ../..
git clone https://github.com/panda-planner-dev/ipc2020-domains data/ipc2020-domains
git -C data/ipc2020-domains checkout 9e31324
git clone https://github.com/ipc2023-htn/ipc2023-domains data/ipc2023-domains
git -C data/ipc2023-domains checkout 46a5665
```

The experiments read the grounded instances and cached repairs directly; no planner,
translator or LLM call is needed to reproduce the results (the one exception is the
optional `llm_baseline` stage, see the top-level README).
