"""Build every figure from results/, run the layout QA, and write figures/provenance.json.

Usage: python figures/src/make_all.py   (from any directory; needs matplotlib and numpy)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fig_audit  # noqa: E402
import fig_ceiling  # noqa: E402
import fig_detect  # noqa: E402
import fig_feedback  # noqa: E402
import fig_gadget  # noqa: E402
import fig_labels  # noqa: E402
import fig_overview  # noqa: E402
import fig_po  # noqa: E402
from style import FIG_DIR, dump_json  # noqa: E402


def main():
    prov, bad = {}, 0
    for mod in (fig_overview, fig_gadget, fig_audit, fig_feedback, fig_po, fig_labels, fig_detect, fig_ceiling):
        res = mod.main()
        res["script"] = f"src/{mod.__name__}.py"
        prov[mod.NAME] = res
        n = len(res["qa"]["problems"])
        bad += n
        print(f"[{'ok' if n == 0 else 'QA'}] {mod.NAME}: QA problems = {n}")
    dump_json(FIG_DIR / "provenance.json", prov)
    print("provenance.json written")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
