"""Corollary 1 scope check: is the unordered reinsertion the MINIMUM-precision
target-valid repair?  True in the gold-edge-only family (precision is monotone
in the added gold pairs); checked here for the unrestricted family on all
posets with n <= 4 (every gold extension as target)."""
import json
from fractions import Fraction

from .posets import PermIndex, all_posets, pairs_from_rows


def popcount(x):
    return bin(x).count("1")


def run(out="results/corollary1_scope.json", max_n=4):
    res = dict(cases=0, gold_only_violations=0, unrestricted_lower_than_unordered=0, example=None,
               unordered_is_unique_ord_minimum=True)
    for n in range(2, max_n + 1):
        idx = PermIndex(n)
        for rows in all_posets(n):
            O = pairs_from_rows(rows)
            leO = idx.le(O)
            for p in range(n):
                R = [(x, y) for x, y in O if x != p and y != p]
                inc_gold = [(x, y) for x, y in O if x == p or y == p]
                if not inc_gold:
                    continue
                leR = idx.le(R)
                base = Fraction(popcount(leR & leO), popcount(leR))
                U = [(x, y) for x in range(n) for y in range(n) if x != y and (x == p or y == p)]
                tb = leO
                while tb:
                    t = tb & -tb
                    tb ^= t
                    res["cases"] += 1
                    worst, arg = base, None
                    for mask in range(1, 1 << len(U)):
                        A = [U[i] for i in range(len(U)) if mask >> i & 1]
                        le = leR
                        for x, y in A:
                            le &= idx.before[x][y]
                        if not le & t:
                            continue           # not target-valid (or cyclic)
                        pr = Fraction(popcount(le & leO), popcount(le))
                        gold_only = all(a in O for a in A)
                        if gold_only and pr < base:
                            res["gold_only_violations"] += 1
                        if pr < worst:
                            worst, arg = pr, A
                    if arg is not None:
                        res["unrestricted_lower_than_unordered"] += 1
                        if res["example"] is None:
                            res["example"] = dict(n=n, gold=sorted(O), p=p, target=list(idx.perms[t.bit_length() - 1]),
                                                  added=arg, unordered_precision=str(base), precision=str(worst))
    json.dump(res, open(out, "w"), indent=1)
    return res


if __name__ == "__main__":
    print(json.dumps(run(), indent=1))
