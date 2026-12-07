"""LLM baseline given the same information as consistent repair (Claude Haiku 5.5).

Question: does an LLM repair pipeline, given the same two example plans,
do as well as exact minimum-cost consistent repair?  The prompt is the published one of the
LLM repair pipeline on this benchmark (Lutalo & Bercher; verbatim from their ``to_cfg.txt``,
masked grammar over the target-pruned flawed domain, ``tcr.data.masking``; on the 95 cohort
instances the target-only prompt is byte-identical to the authors' file in 92 cases, and in the
other 3 two rules whose sort keys tie appear in swapped order), in two conditions:

  target  the published prompt (target plan only)
  plans2  the same prompt plus the two example plans of multiplan_repair's teacher_2 arm
          (identical seed-5001 stream), which the repaired grammar must also produce

Each condition is sampled N_SAMPLES times per instance (model defaults: adaptive thinking,
effort ``medium``; no sampling parameters, which this model does not accept).  A response is
decoded with ``tcr.data.masking.decode_repaired_domain``; it is a VALID repair only if every
changed rule keeps its original symbols in order (insertions only) and the repaired grammar
derives the target; it is CONSISTENT if it also derives both example plans.  Valid repairs are
evaluated with multiplan_repair's Evaluator on the SAME held-out plans as multiplan_repair
(so they compare directly with its teacher_0 / teacher_2 arms on the same instance).

Cohort: cohort2 of agg_multiplan (95 instances).
Run (needs ANTHROPIC_API_KEY or an ``ant auth login`` profile):
  python -m experiments.llm_multiplan submit      # builds prompts, creates one Message Batch
  python -m experiments.llm_multiplan collect     # waits, decodes, verifies, evaluates
Writes results/llm_multiplan_batch.json (batch id, prompt hashes) and
results/llm_multiplan.jsonl (one record per instance).
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import random
import sys
import time

from tcr.cfg.membership import accepts
from tcr.data.masking import build_mask, decode_repaired_domain, render_masked_rules
from tcr.data.sas_adapter import load_instance
from tcr.repair.prune import prune_for_plan

from .agg_multiplan import _in_c2
from .multiplan_repair import K_TEACHER, SEEDS, Evaluator
from .to_audit import ROOT, Labeler
from .to_exact import PCFG
from .to_selector import _window

MODEL = "claude-haiku-5-5"
MAX_TOKENS = 32000
N_SAMPLES = 3
IN = "results/multiplan_repair.jsonl"
META = "results/llm_multiplan_batch.json"
OUT = "results/llm_multiplan.jsonl"

# Verbatim instruction of the published pipeline (to_cfg.txt in the authors' Zenodo artifact).
INSTRUCTION = (
    "I have a context free grammar (CFG). The initial symbol is `A1`. The terminal symbols are just "
    "integers and the non-terminal symbols start with `A`. I also have a target sequence of terminal "
    "symbols which needs to be produced by the grammar. However, the CFG production rules have had some "
    "terminal symbols removed which may now render it impossible to produce the target sequence. Please "
    "attempt to repair the CFG so that the sequence can be produced. The only operations which can be "
    "made to repair the CFG are the insertion of terminal symbols anywhere in existing production rules. "
    "Deleting or reordering symbols in existing production rules and creating new production rules is "
    "prohibited. Please try minimize the total number of terminal symbols inserted into the production "
    "rules so that the CFG can produce the target sequence. Reason about the problem however you wish and "
    "write out whatever working out you want. When you are finished please write a new line with "
    "`Updated production rules:`, and then write a new line for each of the updated production rules "
    "(including `rule_<n>:`), no need to rewrite the production rules which haven't changed. Do not write "
    "anything after the updated production rules.")
EXTRA = ("In addition, the repaired CFG must also produce each of the following valid sequences, which "
         "were produced by the original (unbroken) grammar:")


def _setup(name):
    inst = load_instance(f"{ROOT}/{name}", name=name)
    T, L = inst.target, len(inst.target)
    pf = prune_for_plan(inst.flawed, T)
    pg = prune_for_plan(inst.gold, T)
    pcg = PCFG(pg, L + 2)
    ls = [l for l in _window(L) if pcg.length_prob(l) > 0]
    trng = random.Random(SEEDS["teacher"])          # identical to multiplan_repair
    teach, tries = [], 0
    while len(teach) < max(K_TEACHER) and tries < 4000:
        tries += 1
        w = pcg.sample(trng.choice(ls), trng)
        if w is not None and w != T and w not in teach:
            teach.append(w)
    return inst, T, L, pf, pcg, ls, teach


def prompt(name, cond):
    inst, T, L, pf, pcg, ls, teach = _setup(name)
    mm = build_mask(pf)
    enc = lambda w: " ".join(str(mm.term_to_int[a]) for a in w)
    rules = render_masked_rules(pf, mm)
    body = [f"There are {len(mm.term_to_int)} terminals, ranging from 1 to {len(mm.term_to_int)}.",
            "Each terminal symbol occurs in the target sequence at least once.", "",
            f"There are {len(mm.comp_to_a)} non-terminal symbols, ranging from A1 to A{len(mm.comp_to_a)}.", "",
            "Production rules:", *rules, "", "Target sequence:", enc(T)]
    if cond == "plans2":
        body += ["", EXTRA, *[enc(w) for w in teach[:2]]]
    return INSTRUCTION + '\n\n\n"""\n' + "\n".join(body) + '\n"""'


def _cid(name, cond, s):
    return hashlib.sha1(f"{name}|{cond}|{s}".encode()).hexdigest()[:20]


def submit():
    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    names = sorted(json.loads(l)["name"] for l in open(IN) if _in_c2(json.loads(l)))
    reqs, index = [], {}
    for n in names:
        for cond in ("target", "plans2"):
            p = prompt(n, cond)
            for s in range(N_SAMPLES):
                cid = _cid(n, cond, s)
                index[cid] = dict(name=n, cond=cond, sample=s, prompt_sha1=hashlib.sha1(p.encode()).hexdigest())
                reqs.append(Request(custom_id=cid, params=MessageCreateParamsNonStreaming(
                    model=MODEL, max_tokens=MAX_TOKENS, messages=[{"role": "user", "content": p}])))
    client = anthropic.Anthropic()
    b = client.messages.batches.create(requests=reqs)
    json.dump(dict(batch_id=b.id, model=MODEL, max_tokens=MAX_TOKENS, n_samples=N_SAMPLES,
                   created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), index=index),
              open(META, "w"), indent=1)
    print("batch", b.id, len(reqs), "requests")


def _insertion_only(old, new):
    """True if new is old with terminals inserted (old is a subsequence, extras are terminals)."""
    i = 0
    extra = []
    for x in new:
        if i < len(old) and x == old[i]:
            i += 1
        else:
            extra.append(x)
    return i == len(old), extra


def evaluate(name, texts):
    """texts: {cond: [response text or None, ...]} -> per-instance record."""
    inst, T, L, pf, pcg, ls, teach = _setup(name)
    mm = build_mask(pf)
    lab = Labeler(inst.gold, set(T))
    erng = random.Random(SEEDS["recall"])            # identical held-out set to multiplan_repair
    held = []
    for l in ls:
        held += [pcg.sample(l, erng) for _ in range(60)]
    held = [w for w in held if w is not None and w != T and w not in set(teach)]
    ev = Evaluator(lab, L, held)
    old = {m.mid: m.body for m in pf.methods}
    rec = dict(name=name, conds={})
    for cond, outs in texts.items():
        rows = []
        for s, text in enumerate(outs):
            row = dict(sample=s, answered=text is not None)
            if text is None or "Updated production rules:" not in text:
                row.update(parsed=False, valid=False, consistent=False)
                rows.append(row)
                continue
            tail = text.rsplit("Updated production rules:", 1)[1]
            d = decode_repaired_domain(pf, mm, tail)
            ins, legal = 0, True
            for m in d.methods:
                ok, extra = _insertion_only(old[m.mid], m.body)
                legal &= ok and all(x in pf.primitives for x in extra)
                ins += len(extra)
            derives = legal and accepts(d, T)
            cons = derives and all(accepts(d, w) for w in teach[:2])
            row.update(parsed=True, legal=legal, insertions=ins, valid=derives, consistent=cons)
            if derives:
                row.update(ev.member(d, ("llm", cond, s)))
            rows.append(row)
        rec["conds"][cond] = rows
    rec["stage"] = "ok"
    return rec


def _eval_work(args):
    name, texts = args
    try:
        return evaluate(name, texts)
    except Exception as e:  # noqa: BLE001
        return dict(name=name, stage="error", error=f"{type(e).__name__}: {str(e)[:300]}")


def collect(workers=8):
    import anthropic
    meta = json.load(open(META))
    client = anthropic.Anthropic()
    while True:
        b = client.messages.batches.retrieve(meta["batch_id"])
        if b.processing_status == "ended":
            break
        print("status", b.processing_status, b.request_counts, flush=True)
        time.sleep(120)
    texts, usage = {}, dict(input=0, output=0, errored=0)
    for r in client.messages.batches.results(meta["batch_id"]):
        info = meta["index"][r.custom_id]
        t = None
        if r.result.type == "succeeded":
            msg = r.result.message
            t = "".join(bl.text for bl in msg.content if bl.type == "text")
            usage["input"] += msg.usage.input_tokens
            usage["output"] += msg.usage.output_tokens
        else:
            usage["errored"] += 1
        texts.setdefault(info["name"], {}).setdefault(info["cond"], [None] * meta["n_samples"])[info["sample"]] = t
    meta["usage"] = usage
    json.dump(meta, open(META, "w"), indent=1)
    done = {json.loads(l)["name"] for l in open(OUT)} if os.path.exists(OUT) else set()
    todo = [(n, t) for n, t in sorted(texts.items()) if n not in done]
    with open(OUT, "a") as f, mp.Pool(workers, maxtasksperchild=1) as p:
        for rec in p.imap_unordered(_eval_work, todo):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(rec["name"], rec["stage"], flush=True)
    print("usage", usage)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "submit":
        submit()
    elif cmd == "collect":
        collect(int(sys.argv[2]) if len(sys.argv) > 2 else 8)
    elif cmd == "show":
        print(prompt(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "plans2"))
    else:
        raise SystemExit(__doc__)
