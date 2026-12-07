"""Independent state-transition validator for the grounded PANDA .sas problems.

Reads the classical part of ``out-fuzzed.sas`` (the fuzzer only edits method
bodies, so facts, actions, initial state and goal are those of the original
grounded IPC problem) and decides, for a sequence of primitive task ids, whether
it is EXECUTABLE from the initial state and whether the final state satisfies
the GOAL.  STRIPS semantics with conditional effects as written in the file:
an action is applicable iff all preconditions hold; delete effects are applied
before add effects.

Supported: facts, preconditions, (conditional) add/delete effects, initial
state, goal.  Not interpreted (and irrelevant to executability): mutex groups,
invariants, action costs.  Method preconditions were compiled by the grounder
into ``__method_precondition_*`` primitive actions, so they are covered when the
corresponding primitive appears in the plan.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class ExecModel:
    n_facts: int
    pre: list
    add: list   # per action: list of (conds tuple, fact)
    dele: list
    init: frozenset
    goal: frozenset
    n_actions: int


def _sections(text):
    blocks, cur = {}, None
    for raw in text.splitlines():
        if raw.startswith(";;"):
            cur = raw[2:].strip()
            blocks[cur] = []
        elif cur is not None and raw.strip() != "":
            blocks[cur].append(raw)
    return blocks


def _effects(line):
    xs = [int(x) for x in line.split()]
    assert xs[-1] == -1
    xs = xs[:-1]
    out, i = [], 0
    while i < len(xs):
        k = xs[i]
        conds = tuple(xs[i + 1: i + 1 + k])
        out.append((conds, xs[i + 1 + k]))
        i += k + 2
    return out


def parse_exec(path) -> ExecModel:
    b = _sections(Path(path).read_text())
    n_facts = int(b[next(k for k in b if k.startswith("#state features"))][0])
    al = b[next(k for k in b if k.startswith("Actions"))]
    n = int(al[0])
    pre, add, dele = [], [], []
    for a in range(n):
        base = 1 + 4 * a
        p = [int(x) for x in al[base + 1].split()]
        assert p[-1] == -1
        pre.append(tuple(p[:-1]))
        add.append(_effects(al[base + 2]))
        dele.append(_effects(al[base + 3]))
    assert len(al) == 1 + 4 * n, (len(al), n)
    init = [int(x) for x in b[next(k for k in b if k.startswith("Initial State"))][0].split()]
    goal_lines = b[next(k for k in b if k.startswith("Goal"))]
    goal = [int(x) for x in goal_lines[0].split()] if goal_lines else [-1]
    assert init[-1] == -1 and goal[-1] == -1
    return ExecModel(n_facts, pre, add, dele, frozenset(init[:-1]), frozenset(goal[:-1]), n)


def execute(model: ExecModel, trace):
    """trace: sequence of 't{k}' primitive ids. Returns (executable, goal_ok,
    first_failing_index or None)."""
    state = set(model.init)
    for i, t in enumerate(trace):
        a = int(t[1:])
        if a >= model.n_actions:
            return False, False, i
        if any(f not in state for f in model.pre[a]):
            return False, False, i
        adds = [f for c, f in model.add[a] if all(x in state for x in c)]
        dels = [f for c, f in model.dele[a] if all(x in state for x in c)]
        state.difference_update(dels)
        state.update(adds)
    return True, model.goal <= state, None
